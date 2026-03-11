import torch
import math

# ============================================
# SECTION 1: Small Hadamard Matrices
# ============================================
# To add new K: just add a function here!

def get_had12(device='cpu'):
    """
    K=12: Hadamard matrix for OPT models.
    Supports dimensions: 768 (12×64), 3072 (12×256), 6144 (12×512), etc.
    Source: http://www.neilsloane.com/hadamard/
    """
    H = torch.tensor([
        [1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1,  1],
        [1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1, -1],
        [1, -1,  1,  1, -1,  1, -1, -1, -1,  1,  1,  1],
        [1,  1, -1,  1,  1, -1,  1, -1, -1, -1,  1,  1],
        [1,  1,  1, -1,  1,  1, -1,  1, -1, -1, -1,  1],
        [1,  1,  1,  1, -1,  1,  1, -1,  1, -1, -1, -1],
        [1, -1,  1,  1,  1, -1,  1,  1, -1,  1, -1, -1],
        [1, -1, -1,  1,  1,  1, -1,  1,  1, -1,  1, -1],
        [1, -1, -1, -1,  1,  1,  1, -1,  1,  1, -1,  1],
        [1,  1, -1, -1, -1,  1,  1,  1, -1,  1,  1, -1],
        [1, -1,  1, -1, -1, -1,  1,  1,  1, -1,  1,  1],
    ], dtype=torch.float32, device=device)
    return H

def get_had20(device='cpu'):
    """
    K=20: Hadamard matrix for various models.
    Supports dimensions: 1280 (20×64), 2560 (20×128), 5120 (20×256), etc.
    Source: http://www.neilsloane.com/hadamard/
    """
    H = torch.tensor([
        [+1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [+1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1],
        [+1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1],
        [+1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1],
        [+1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1],
        [+1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1],
        [+1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1],
        [+1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1],
        [+1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1],
        [+1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1],
        [+1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1, -1],
        [+1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1, +1],
        [+1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1, -1],
        [+1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1, -1],
        [+1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1, -1],
        [+1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1, -1],
        [+1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1, +1],
        [+1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1, +1],
        [+1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1, -1],
        [+1, -1, +1, +1, -1, -1, -1, -1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, +1, +1],
    ], dtype=torch.float32, device=device)
    return H

def get_had28(device='cpu'):
    """
    K=28: Hadamard matrix for various models.
    Supports dimensions: 1792 (28×64), 3584 (28×128), 7168 (28×256), etc.
    Source: http://www.neilsloane.com/hadamard/
    """
    H = torch.tensor([
        [+1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [+1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, -1, -1, +1, +1, +1, +1, -1],
        [+1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, -1, -1, +1, +1, +1, +1],
        [+1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, -1, -1, +1, +1, +1],
        [+1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, -1, -1, +1, +1],
        [+1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, -1, -1, +1],
        [+1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, -1, -1],
        [+1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1, -1],
        [+1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, -1],
        [+1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1],
        [+1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1],
        [+1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1],
        [+1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1],
        [+1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1],
        [+1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1],
        [+1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1],
        [+1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1],
        [+1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1],
        [+1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1, -1],
        [+1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1, -1],
        [+1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1, +1],
        [+1, +1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1, +1],
        [+1, +1, +1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1, +1],
        [+1, -1, +1, +1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1, +1],
        [+1, -1, -1, +1, +1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1, -1],
        [+1, -1, -1, -1, +1, +1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1, +1],
        [+1, -1, -1, -1, -1, +1, +1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1, -1],
        [+1, +1, -1, -1, -1, -1, +1, +1, +1, +1, -1, +1, -1, -1, +1, -1, +1, +1, +1, +1, -1, -1, -1, -1, +1, -1, +1, +1],
    ], dtype=torch.float32, device=device)
    return H

# ============================================
# SECTION 2: Registry System (Modular!)
# ============================================
# To add new K: add (K, function) to this list!

HADAMARD_REGISTRY = [
    (28, get_had28),  # Check largest K first
    (20, get_had20),
    (12, get_had12),
]

# ============================================
# SECTION 3: Helper Functions
# ============================================

def is_pow2(n):
    """Check if n is a power of 2."""
    return (n & (n - 1) == 0) and n > 0

def get_hadK_and_K(n):
    """
    Detects if n = K × 2^m and returns (get_hadK_fn, K).
    Returns (None, None) if dimension not supported.

    Examples:
      768 = 12 × 64  → (get_had12, 12)
      2560 = 20 × 128 → (get_had20, 20)
      1024 = 1 × 1024 → (None, 1)  [pure power of 2]
      2304 → (None, None)  [not supported]
    """
    # Check registered K values (largest first)
    for K, get_hadK_fn in HADAMARD_REGISTRY:
        if n % K == 0:
            remainder = n // K
            if is_pow2(remainder):
                return (get_hadK_fn, K)

    # Pure power of 2 (K=1 means no small Hadamard needed)
    if is_pow2(n):
        return (None, 1)

    # Not supported
    return (None, None)

# ============================================
# SECTION 4: Fast Walsh-Hadamard Transform
# ============================================
# Based on Cornell's efficient O(n log n) algorithm

def fast_walsh_hadamard_transform(x, K):
    """
    Fast Walsh-Hadamard Transform (FWHT) for x with dimension n = K × 2^m.

    Applies the transform iteratively using butterfly operations until
    reaching size K. This is O(n log(n/K)) instead of O(n²).

    Algorithm:
      Repeatedly split array into pairs and apply:
        [a, b] → [a+b, a-b]
      Until we reach chunks of size K.

    Args:
      x: input tensor, shape [..., n]
      K: stop when chunks reach size K (typically 12, 20, or 28)

    Returns:
      Transformed tensor, same shape as input
    """
    # Get the last dimension size
    n = x.shape[-1]

    # Reshape to [batch, n, 1] for easier manipulation
    original_shape = x.shape
    input_tensor = x.reshape(-1, n, 1)
    output_tensor = input_tensor.clone()

    # FWHT butterfly loop
    while input_tensor.shape[1] > K:
        # Reshape to expose pairs: [batch, n/2, 2, depth]
        batch_size = input_tensor.shape[0]
        current_size = input_tensor.shape[1]
        current_depth = input_tensor.shape[2]

        input_tensor = input_tensor.view(batch_size, current_size // 2, 2, current_depth)
        output_tensor = output_tensor.view(input_tensor.shape)

        # Hadamard butterfly: [x, y] → [x+y, x-y]
        output_tensor[:, :, 0, :] = input_tensor[:, :, 0, :] + input_tensor[:, :, 1, :]
        output_tensor[:, :, 1, :] = input_tensor[:, :, 0, :] - input_tensor[:, :, 1, :]

        # Flatten depth dimension: [batch, n/2, 2*depth]
        # The depth grows as we iterate: 1 -> 2 -> 4 -> 8 -> ...
        output_tensor = output_tensor.view(batch_size, current_size // 2, current_depth * 2)

        # Swap for next iteration
        input_tensor, output_tensor = output_tensor, input_tensor

    # Reshape back to original shape
    result = input_tensor.reshape(original_shape)
    return result

# ============================================
# SECTION 5: FastHadamardMatrix Wrapper Class
# ============================================

class _FastHadamardAbs:
    """
    Helper class for FastHadamardMatrix.abs()

    For a randomized Hadamard matrix U = H @ P @ D:
    - The maximum absolute entry is always 1/√n
    - This is because H has entries ±1/√n, and P, D don't change magnitudes

    This helper allows method.py to call U.abs().max().item()
    """
    def __init__(self, n):
        self.n = n

    def max(self):
        """Returns the maximum absolute value (1/√n)"""
        return _FastHadamardMax(1.0 / math.sqrt(self.n))

class _FastHadamardMax:
    """Helper class that implements .item() for the max value"""
    def __init__(self, value):
        self.value = value

    def item(self):
        """Returns the scalar value"""
        return self.value

class FastHadamardMatrix:
    """
    A matrix-like object that performs fast Hadamard transforms.

    Acts like a torch.Tensor matrix from method.py's perspective, but
    internally uses O(n log n) FWHT instead of O(n²) matrix multiply.

    Supports:
      - U @ w (matrix multiply via __matmul__)
      - U.T (transpose via property)
      - U.to(device) (device movement)
      - U.shape, U.device, U.dtype (properties)

    This is the "disguise" that lets fast FWHT work with existing code!
    """

    def __init__(self, n, hadK, K, perm, inv_perm, signs, device, dtype, transposed=False):
        """
        Args:
          n: dimension size
          hadK: K×K Hadamard matrix (or None if K=1)
          K: factor size (1, 12, 20, 28, etc.)
          perm: forward permutation indices
          inv_perm: inverse permutation indices
          signs: random ±1 diagonal signs
          device: torch device
          dtype: torch dtype
          transposed: whether this represents the transposed matrix
        """
        self.n = n
        self.hadK = hadK
        self.K = K
        self.perm = perm
        self.inv_perm = inv_perm
        self.signs = signs
        self._device = device
        self._dtype = dtype
        self.transposed = transposed

    def __matmul__(self, other):
        """
        Matrix multiplication: self @ other

        This is called when method.py does: U @ w

        Forward (not transposed): Apply D, H (FWHT), P
        Transpose: Apply P^-1, H^T (FWHT), D^T
        """
        if not self.transposed:
            # Forward: U @ w where U = H @ P @ D
            # Apply in order: D, then P, then H

            # Step 1: Apply diagonal signs (D)
            # D @ w multiplies each row of w by the diagonal element
            if other.dim() == 1:
                x = other * self.signs
            else:
                # Broadcast signs to match: [n, 1] * [n, m] = [n, m]
                x = other * self.signs.unsqueeze(-1)

            # Step 2: Apply permutation (P) - permute rows
            x = x[self.perm, ...]

            # Step 3: Apply FWHT (H) - operates on columns
            # Transpose so we can apply row-wise, then transpose back
            x = fast_walsh_hadamard_transform(x.T, self.K).T

            # Step 4: Apply small K×K Hadamard if needed
            if self.K > 1 and self.hadK is not None:
                # Transpose so last dim is n, reshape to apply hadK
                x_T = x.T if x.dim() > 1 else x
                original_shape = x_T.shape
                batch_dims = original_shape[:-1]
                x_T = x_T.reshape(-1, self.K, self.n // self.K)
                # Apply hadK: [batch, K, K] @ [batch, K, n/K] = [batch, K, n/K]
                x_T = torch.bmm(
                    self.hadK.unsqueeze(0).expand(x_T.shape[0], -1, -1),
                    x_T
                )
                x_T = x_T.reshape(*batch_dims, self.n)
                x = x_T.T if other.dim() > 1 else x_T

            # Step 5: Normalize by 1/√n
            x = x / math.sqrt(self.n)

        else:
            # Transpose: U.T @ w where U = H @ P @ D
            # U.T = D.T @ P.T @ H.T = D @ P^-1 @ H
            # Apply in order: H, then P^-1, then D

            x = other

            # Step 1: Apply small K×K Hadamard first
            if self.K > 1 and self.hadK is not None:
                x_T = x.T if x.dim() > 1 else x
                original_shape = x_T.shape
                batch_dims = original_shape[:-1]
                x_T = x_T.reshape(-1, self.K, self.n // self.K)
                # For transpose, we use hadK.T (but Hadamard is symmetric)
                x_T = torch.bmm(
                    self.hadK.T.unsqueeze(0).expand(x_T.shape[0], -1, -1),
                    x_T
                )
                x_T = x_T.reshape(*batch_dims, self.n)
                x = x_T.T if other.dim() > 1 else x_T

            # Step 2: Apply FWHT (H^T = H, symmetric) - operates on columns
            x = fast_walsh_hadamard_transform(x.T, self.K).T

            # Step 3: Apply inverse permutation (P^-1) - on rows
            x = x[self.inv_perm, ...]

            # Step 4: Apply diagonal signs (D^T = D, diagonal)
            if x.dim() == 1:
                x = x * self.signs
            else:
                x = x * self.signs.unsqueeze(-1)

            # Step 5: Normalize by 1/√n
            x = x / math.sqrt(self.n)

        return x

    def __rmatmul__(self, other):
        """
        Right matrix multiplication: other @ self

        This is called when method.py does: tensor @ V.T
        where tensor is the result of U @ w

        For matrix multiplication: (A @ B).T = B.T @ A.T
        So: other @ self = (self.T @ other.T).T
        """
        # Transpose other, multiply by self.T, then transpose back
        result = self.T @ other.T
        return result.T

    @property
    def T(self):
        """
        Transpose property: U.T

        Returns a new FastHadamardMatrix with transposed flag flipped.
        This is called when method.py does: V.T
        """
        return FastHadamardMatrix(
            self.n, self.hadK, self.K, self.perm, self.inv_perm, self.signs,
            self._device, self._dtype,
            transposed=(not self.transposed)
        )

    def to(self, *args, **kwargs):
        """
        Move to device/dtype: U.to('cuda') or U.to(torch.float32)

        This is called when method.py does: U.to(device)
        """
        device = kwargs.get('device', None)
        dtype = kwargs.get('dtype', None)

        # Parse positional args
        for arg in args:
            if isinstance(arg, torch.device) or isinstance(arg, str):
                device = arg
            elif isinstance(arg, torch.dtype):
                dtype = arg

        # Move components to new device/dtype
        new_hadK = self.hadK.to(device=device, dtype=dtype) if self.hadK is not None else None
        new_perm = self.perm.to(device=device) if device else self.perm
        new_inv_perm = self.inv_perm.to(device=device) if device else self.inv_perm
        new_signs = self.signs.to(device=device, dtype=dtype) if device or dtype else self.signs

        new_device = device if device else self._device
        new_dtype = dtype if dtype else self._dtype

        return FastHadamardMatrix(
            self.n, new_hadK, self.K, new_perm, new_inv_perm, new_signs,
            new_device, new_dtype, self.transposed
        )

    def cpu(self):
        """Move to CPU: U.cpu()"""
        return self.to(device='cpu')

    def cuda(self, device=None):
        """Move to CUDA: U.cuda() or U.cuda(0)"""
        if device is None:
            return self.to(device='cuda')
        else:
            return self.to(device=f'cuda:{device}')

    def abs(self):
        """
        Returns absolute value "matrix" for incoherence calculation.

        For a randomized Hadamard matrix U = H @ P @ D:
        - H is normalized Hadamard (entries are ±1/√n)
        - P is permutation (doesn't change absolute values)
        - D is diagonal with ±1 (doesn't change absolute values)

        So max|U| = 1/√n exactly.

        Returns a helper object that implements .max()
        """
        return _FastHadamardAbs(self.n)

    @property
    def shape(self):
        """Matrix shape: (n, n)"""
        return (self.n, self.n)

    @property
    def device(self):
        """Device property"""
        return self._device

    @property
    def dtype(self):
        """Dtype property"""
        return self._dtype

    def __repr__(self):
        """String representation"""
        return (f"FastHadamardMatrix(n={self.n}, K={self.K}, "
                f"device={self._device}, dtype={self._dtype}, "
                f"transposed={self.transposed})")

# ============================================
# SECTION 6: Main API
# ============================================

def rand_ortho_hadamard(n, device='cpu', dtype=torch.float32):
    """
    Returns a randomized Hadamard orthogonal matrix using fast FWHT.

    From method.py's perspective, this returns a matrix-like object that
    supports @, .T, .to(), etc. Internally uses O(n log n) algorithm.

    Randomization: U = H @ P @ D
      - H: Hadamard matrix (applied via fast FWHT)
      - P: Random permutation (breaks structure)
      - D: Random diagonal signs ±1 (improves incoherence)

    Args:
      n: dimension (must be power-of-2 or K×power-of-2)
      device: torch device ('cpu' or 'cuda')
      dtype: torch dtype (default: float32)

    Returns:
      FastHadamardMatrix object (acts like n×n orthogonal matrix)

    Raises:
      ValueError: if dimension not supported

    Memory usage:
      - Full matrix approach: O(n²)
      - This approach: O(K²) + O(n) where K ∈ {12, 20, 28}
      - For n=768, K=12: ~2KB instead of 2.4MB!

    Usage from method.py (no changes needed!):
      U = rand_ortho_hadamard(w.shape[0])
      V = rand_ortho_hadamard(w.shape[1])
      w_rotated = U @ w @ V.T  # Works exactly as before!
    """
    # Detect factorization
    get_hadK_fn, K = get_hadK_and_K(n)

    if K is None:
        # Not supported - raise error
        supported_K = [k for k, _ in HADAMARD_REGISTRY]
        raise ValueError(
            f"Dimension {n} not supported for Hadamard transform.\n"
            f"Supported: power-of-2 OR K×(power-of-2) where K in {supported_K}.\n"
            f"Hint: Use preproc_proj_extra=1 or 2 (butterfly mode) for this dimension."
        )

    # Generate randomization parameters
    perm = torch.randperm(n, device=device)
    inv_perm = torch.argsort(perm)  # Compute inverse permutation
    signs = torch.randint(0, 2, (n,), device=device, dtype=dtype) * 2 - 1

    # Get small K×K Hadamard if needed
    if K > 1:
        hadK = get_hadK_fn(device=device)
    else:
        hadK = None

    # Return wrapper object that acts like a matrix
    return FastHadamardMatrix(n, hadK, K, perm, inv_perm, signs, device, dtype, transposed=False)
