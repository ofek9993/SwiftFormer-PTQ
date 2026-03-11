import time
import torch
import torch.nn as nn
import transformers
import primefac
import scipy
import scipy.stats
import math

from quant import Quantizer
from hadamard_rotation import rand_ortho_hadamard  # NEW: Import Hadamard

DEBUG = False

# =========================================================================
# Butterfly & Rotation Utilities
# =========================================================================

def butterfly_factors(n):
    pf = list(primefac.primefac(n))
    return (math.prod(pf[0::2]), math.prod(pf[1::2]))

def gen_rand_orthos(m,p):
    if (p != 2):
        return torch.tensor(scipy.stats.special_ortho_group.rvs(p, size=m)).to(torch.float32)
    X = torch.zeros(m,2,2)
    t = torch.rand(m) * (2 * math.pi) 
    sin_t = torch.sin(t)
    cos_t = torch.cos(t)
    X[:,0,0] = cos_t
    X[:,1,1] = cos_t
    X[:,0,1] = sin_t
    X[:,1,0] = -sin_t
    return X

# generates a random orthogonal butterfly matrix of dimension n
def gen_rand_ortho_butterfly(n):
    return ([gen_rand_orthos(n//p, p) for p in butterfly_factors(n)], torch.randperm(n), torch.randperm(n))

# generates a random orthogonal butterfly matrix of dimension n, without blocking
def gen_rand_ortho_butterfly_noblock(n):
    return ([gen_rand_orthos(1, p) for p in butterfly_factors(n)], torch.randperm(n), torch.randperm(n))

# generates a random orthogonal butterfly matrix of dimension n, no permutation, but yes blocking
def gen_rand_ortho_butterfly_nopermute(n):
    return ([gen_rand_orthos(n//p, p) for p in butterfly_factors(n)], torch.arange(n), torch.arange(n))

# multiply by a random orthogonal butterfly matrix
def mul_ortho_butterfly(Bpp, x):
    (B, p_in, p_out) = Bpp
    assert((len(x.shape) == 1) or (len(x.shape) == 2))
    orig_dim = 2
    if (len(x.shape) == 1):
        (n,) = x.shape
        x = x.reshape(n,1)
        orig_dim = 1
    (n,q) = x.shape
    x = x[p_in,:]
    pfn = tuple(butterfly_factors(n))
    for i in range(len(pfn)):
        mpfx = math.prod(pfn[0:i])
        p = pfn[i]
        msfx = math.prod(pfn[(i+1):])
        x = x.reshape(mpfx, p, msfx, q).permute(0,2,1,3).reshape(mpfx * msfx, p, q)
        x = B[i] @ x
        x = x.reshape(mpfx, msfx, p, q).permute(0,2,1,3).reshape(n,q)
    x = x[p_out,:]
    if (orig_dim == 1):
        x = x.reshape(n)
    return x

# generates a random orthogonal butterfly matrix of dimension n
# and converts it to a dense matrix
def rand_ortho_butterfly(n):
    return mul_ortho_butterfly(gen_rand_ortho_butterfly(n), torch.eye(n))

def rand_ortho_butterfly_noblock(n):
    return mul_ortho_butterfly(gen_rand_ortho_butterfly_noblock(n), torch.eye(n))

def rand_ortho_butterfly_nopermute(n):
    return mul_ortho_butterfly(gen_rand_ortho_butterfly_nopermute(n), torch.eye(n))

# =========================================================================
# Quantization Method Class
# =========================================================================

class QuantMethod:
    '''
    Base class for quantization methods
    '''
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device
        W = layer.weight.data.clone()
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if isinstance(self.layer, transformers.Conv1D):
            W = W.t()
        self.rows = W.shape[0]
        self.columns = W.shape[1]
        self.H = torch.zeros((self.columns, self.columns), dtype=torch.float64, device=self.dev)
        self.nsamples = 0
        self.preproc_done = False
        
        # [FIX] 1. Save Original Spatial Weight for final error reference
        self.original_spatial_W = layer.weight.data.clone()

        # [FIX] 2. Monitor to store error snapshots
        self.monitor = {
            'rotated_error_sample': None, # Error vector inside the rotated domain
            'spatial_error_sample': None, # Error vector after un-rotating (final weight)
            'rotated_max': 0.0,
            'spatial_max': 0.0
        }
        self.W_rotated_ref = None # To store the "clean" rotated weight

    def add_batch(self, inp, out):
        if DEBUG:
            self.inp1 = inp
            self.out1 = out
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or isinstance(
                self.layer, transformers.Conv1D):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        if isinstance(self.layer, nn.Conv2d):
            unfold = nn.Unfold(self.layer.kernel_size,
                               dilation=self.layer.dilation,
                               padding=self.layer.padding,
                               stride=self.layer.stride)
            inp = unfold(inp)
            inp = inp.permute([1, 0, 2])
            inp = inp.flatten(1)
        self.nsamples += tmp
        inp = inp.to(torch.float64)
        self.H.add_(inp.matmul(inp.t()))

    def post_batch(self):
        self.H = (self.H / self.nsamples).to(torch.float32)

    def preproc(self, preproc_gptqH=False, percdamp=.01,
                preproc_rescale=False, preproc_proj=False, preproc_proj_extra=0):
        """
        optional preprocessing: scales w,H diagonally, or random projection
        run gptqH last
        preproc_proj_extra:
        0: 2 factor butterfly + permute
        1: 2 factor butterfly + permute + no blocking (default)
        2: 2 factor butterfly + no permute
        3: Hadamard rotation (NEW)
        """
        self.preproc_gptqH   = preproc_gptqH
        self.preproc_rescale = preproc_rescale
        self.preproc_proj    = preproc_proj
        if preproc_rescale:
            w = self.layer.weight.data.clone().to(torch.float32)
            H = self.H.to(torch.float32)
            H /= H.abs().max()
            diagH = torch.diag(H)
            diagW2 = torch.diag(w.T @ w)
            diagH = torch.clamp(diagH, min=1e-8)
            diagW2 = torch.clamp(diagW2, min=1e-8)
            scaleWH = (diagH / diagW2).sqrt().sqrt().to(torch.float32)
            scaleWH = scaleWH.clamp(min=1e-8)
            w *= scaleWH[None,:]
            H /= scaleWH[None,:]
            H /= scaleWH[:,None]
            w = w.to(torch.float32)
            scaleWH = scaleWH.to(torch.float32)
            self.scaleWH = scaleWH.cpu()
            self.layer.weight.data = w.to(self.layer.weight.data.dtype)
            self.H.data = H.to(self.H.data.dtype)
        if preproc_proj:
            w = self.layer.weight.data.clone().to(torch.float32)
            H = self.H.data.clone().to(torch.float32)
            # Flatten Conv2d weights [out, in, kH, kW] → [out, in*kH*kW] for 2D rotation
            w_orig_shape = w.shape
            if w.dim() > 2:
                w = w.flatten(1)
            self.w_orig_shape = w_orig_shape  # saved for postproc reshape
            #
            if preproc_proj_extra == 0:
                U = rand_ortho_butterfly(w.shape[0]).to(torch.float32).to(w.device)
                V = rand_ortho_butterfly(w.shape[1]).to(torch.float32).to(w.device)
            elif preproc_proj_extra == 1:
                U = rand_ortho_butterfly_noblock(w.shape[0]).to(torch.float32).to(w.device)
                V = rand_ortho_butterfly_noblock(w.shape[1]).to(torch.float32).to(w.device)
            elif preproc_proj_extra == 2:
                U = rand_ortho_butterfly_nopermute(w.shape[0]).to(torch.float32).to(w.device)
                V = rand_ortho_butterfly_nopermute(w.shape[1]).to(torch.float32).to(w.device)
            elif preproc_proj_extra == 3:
                # NEW: Hadamard rotation (Option 3)
                U = rand_ortho_hadamard(w.shape[0]).to(torch.float32).to(w.device)
                V = rand_ortho_hadamard(w.shape[1]).to(torch.float32).to(w.device)
            #EH = torch.linalg.eigh(H)
            #H = (EH.eigenvectors @ torch.diag(EH.eigenvalues.relu() * H.shape[0] / (EH.eigenvalues.relu().sum() + 1e-8) + 1e-2) @ EH.eigenvectors.T).to(w.device)
            #H = H.to(torch.float32)
            H = H * (H.shape[0] / (torch.trace(H) + 1e-8)) + 1e-2 * torch.eye(H.shape[0], device=w.device)
            H = H.to(torch.float32)
            w = U @ w @ V.T
            H = V @ H @ V.T
            self.projU = U.cpu()
            self.projV = V.cpu()
            # --- NEW: CALCULATE AND PRINT MU (INCOHERENCE) ---
            N = w.shape[0] # Rows
            max_entry_U = self.projU.abs().max().item()
            mu_U = max_entry_U * math.sqrt(N)

            M = w.shape[1] # Cols
            max_entry_V = self.projV.abs().max().item()
            mu_V = max_entry_V * math.sqrt(M)

            print(f"   [Incoherence Check] N={N}, Max|U|={max_entry_U:.6f} => mu_U={mu_U:.4f}")
            print(f"   [Incoherence Check] M={M}, Max|V|={max_entry_V:.6f} => mu_V={mu_V:.4f}")
            # ------------------------------------------------
            # Store rotated weight as 2D (quantizer works on 2D); postproc will reshape
            self.layer.weight.data = w.to(self.layer.weight.data.dtype)
            self.H.data = H.to(self.H.data.dtype)
        # H modification from gptq
        if self.preproc_gptqH:
            w = self.layer.weight.data.clone()
            H = self.H.data.clone()
            dead = torch.diag(H) == 0
            H[dead, dead] = 1
            w[:, dead] = 0
            damp = percdamp * torch.mean(torch.diag(H))
            diag = torch.arange(self.columns, device=self.dev)
            H[diag, diag] += damp
            self.layer.weight.data = w.to(self.layer.weight.data.dtype)
            self.H.data = H.to(self.H.data.dtype)
        self.preproc_done = True
        
        # [FIX] Save a reference of the weight IN THE ROTATED/SCALED DOMAIN
        # This is the "Ideal" weight before quantization/faults attack it.
        self.W_rotated_ref = self.layer.weight.data.clone().float()
    
    def postproc(self):
        assert self.preproc_done is True
        
        # [FIX] 1. Capture Error in the ROTATED/Internal Domain
        # Current self.layer.weight.data is Quantized + Faulty, but still Rotated.
        if self.W_rotated_ref is not None:
            W_curr_rot = self.layer.weight.data.float()
            
            # Calculate the "Spike" (The error inside the rotation)
            diff_rot = (self.W_rotated_ref - W_curr_rot).abs().flatten()
            
            self.monitor['rotated_max'] = diff_rot.max().item()
            # Save a sample (e.g. first 2000 weights) for the graph
            self.monitor['rotated_error_sample'] = diff_rot[:2000].cpu()

        # --- Standard Inverse Processing (Un-Smearing) ---
        if self.preproc_proj:
            w = self.layer.weight.data.clone().to(torch.float32)
            H = self.H.data.clone().to(torch.float32)
            U = self.projU.to(w.device)
            V = self.projV.to(w.device)
            # weight may be stored as 2D after preproc flatten; un-rotate then reshape
            if w.dim() > 2:
                w = w.flatten(1)
            w = (U.T @ w @ V)
            H = (V.T @ H @ V)
            # Restore original Conv2d shape if it was flattened in preproc
            if hasattr(self, 'w_orig_shape') and len(self.w_orig_shape) > 2:
                w = w.reshape(self.w_orig_shape)
            self.layer.weight.data = w.to(self.layer.weight.data.dtype)
            self.H.data = H.to(self.H.data.dtype)
        if self.preproc_rescale:
            w = self.layer.weight.data.clone()
            H = self.H.data.clone()
            scaleWH = self.scaleWH.to(w.device)
            w = w / scaleWH[None,:]
            H = H * scaleWH[:,None]
            H = H * scaleWH[None,:]
            self.layer.weight.data = w.to(self.layer.weight.data.dtype)
            self.H.data = H.to(self.H.data.dtype)
        
        # [FIX] 2. Capture Spatial Sample (Optional, but good for debugging)
        self.monitor['spatial_weight_sample'] = self.layer.weight.data.flatten()[:2000].cpu()    

    def free(self):
        if DEBUG:
            self.inp1 = None
            self.out1 = None
        self.H        = None
        self.Losses   = None
        self.Trace    = None
        self.scaleWH  = None
        self.projU    = None
        self.projV    = None
        self.W_rotated_ref = None # Clear memory
        torch.cuda.empty_cache()

    def error_compute(self, full_W, quant_W):
        # [FIX] Always compare against the Saved Spatial Original to be safe
        # full_W argument is ignored to prevent "Rotated vs Spatial" comparison bugs.
        real_full_W = self.original_spatial_W.to(self.dev).float()
        real_quant_W = quant_W.float()

        # Flatten Conv2d weights [out, in, kH, kW] -> [out, in*kH*kW] for matmul
        if real_full_W.dim() > 2:
            real_full_W = real_full_W.flatten(1)
        if real_quant_W.dim() > 2:
            real_quant_W = real_quant_W.flatten(1)

        # Compute Standard Hessian Error
        self.error = ((real_full_W - real_quant_W) @ self.H.type(torch.float)
                      @ (real_full_W - real_quant_W).T).trace().item()
        self.Hmag = self.H.max().item()
        # Check the scale to confirm the math
        print(f"DEBUG: Average Scale: {self.quantizer.scale.mean().item():.6f}")
        print(f"DEBUG: Max Scale: {self.quantizer.scale.max().item():.6f}")
        # [FIX] Compute Spatial Error Stats for the Graph
        diff_spatial = (real_full_W - real_quant_W).abs().flatten()
        self.monitor['spatial_max'] = diff_spatial.max().item()
        self.monitor['spatial_error_sample'] = diff_spatial[:2000].cpu()