#!/usr/bin/env python3
"""
SwiftFormer QuIP-based Post-Training Quantization

Applies QuIP's rotation-based PTQ methods to SwiftFormer vision model.
Two-path mixed strategy:
  Path A: Butterfly rotation + qfn_b (pointwise convs, linear layers)
  Path B: No rotation + qfn_a (depthwise convs, stem convs)

Usage:
    python3 swiftformer_quip_ptq.py --wbits 3 --proj_extra 0
    python3 swiftformer_quip_ptq.py --wbits 2 --proj_extra 1
"""

import sys
import os
import argparse
import copy
import json
import time
import math

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import requests

# Add QuIP to path (files copied to workspace for Docker compatibility)
sys.path.insert(0, '/workspace')
from method import QuantMethod
from quant import Quantizer
from near import Nearest
from gptq import GPTQ


# =============================================================================
# BatchNorm Fusion
# =============================================================================

def fuse_bn_into_conv(conv, bn):
    """
    Fuse BatchNorm parameters into preceding Conv2d layer.

    At inference: out = gamma * (conv(x) - mean) / sqrt(var + eps) + beta
    Fused:        out = w_fused * x + b_fused  (single conv, no BN needed)

    Returns new weight and bias tensors (does not modify in-place).
    """
    gamma = bn.weight.data
    beta = bn.bias.data
    mean = bn.running_mean
    var = bn.running_var
    eps = bn.eps

    scale = gamma / torch.sqrt(var + eps)

    # Conv weight shape: [out_C, in_C/groups, kH, kW]
    w_fused = conv.weight.data * scale.view(-1, 1, 1, 1)

    if conv.bias is not None:
        b_fused = scale * (conv.bias.data - mean) + beta
    else:
        b_fused = scale * (-mean) + beta

    return w_fused, b_fused


def fuse_model_batchnorms(model):
    """
    Find all Conv2d -> BatchNorm2d pairs and fuse them.
    Returns list of fused (conv_name, bn_name) pairs for reporting.
    """
    fused_pairs = []
    # Build parent-child mapping for module replacement
    named_modules = dict(model.named_modules())

    # Find Conv->BN pairs by looking at Sequential containers and known patterns
    for name, module in named_modules.items():
        # Pattern 1: Sequential containers (stem)
        if isinstance(module, nn.Sequential):
            children = list(module.children())
            for i in range(len(children) - 1):
                if isinstance(children[i], nn.Conv2d) and isinstance(children[i + 1], nn.BatchNorm2d):
                    conv = children[i]
                    bn = children[i + 1]
                    w_fused, b_fused = fuse_bn_into_conv(conv, bn)
                    conv.weight.data = w_fused
                    if conv.bias is None:
                        conv.bias = nn.Parameter(b_fused)
                    else:
                        conv.bias.data = b_fused
                    # Replace BN with identity
                    module[i + 1] = nn.Identity()
                    conv_name = f"{name}.{i}"
                    bn_name = f"{name}.{i + 1}"
                    fused_pairs.append((conv_name, bn_name))

        # Pattern 2: ConvEncoder and SwiftFormerLocalRepresentation
        # dwconv -> norm (BatchNorm2d)
        if hasattr(module, 'dwconv') and hasattr(module, 'norm'):
            if isinstance(module.dwconv, nn.Conv2d) and isinstance(module.norm, nn.BatchNorm2d):
                w_fused, b_fused = fuse_bn_into_conv(module.dwconv, module.norm)
                module.dwconv.weight.data = w_fused
                if module.dwconv.bias is None:
                    module.dwconv.bias = nn.Parameter(b_fused)
                else:
                    module.dwconv.bias.data = b_fused
                module.norm = nn.Identity()
                fused_pairs.append((f"{name}.dwconv", f"{name}.norm"))

        # Pattern 3: Mlp block - norm1 -> fc1
        # SKIPPED: norm1 is BN->Conv (not Conv->BN), so the BN scale factors
        # are absorbed into the INPUT columns of fc1's weight matrix.
        # For channels with low activation variance (small std), gamma/std can
        # be very large (e.g. 50x), inflating those weight columns catastrophically.
        # The per-row (per-output-channel) quantizer cannot compensate for
        # per-column magnitude variation, causing Hessian errors up to 9000+.
        # Solution: leave norm1 and fc1 as separate ops. norm1 still runs at
        # inference (normalising inputs to fc1), the model is mathematically
        # identical, and fc1 weights stay in their original well-behaved range.

        # Pattern 4: Embedding block - proj -> norm
        if hasattr(module, 'proj') and hasattr(module, 'norm'):
            if isinstance(module.proj, nn.Conv2d) and isinstance(module.norm, nn.BatchNorm2d):
                if not hasattr(module, 'dwconv'):  # Don't re-process ConvEncoder
                    w_fused, b_fused = fuse_bn_into_conv(module.proj, module.norm)
                    module.proj.weight.data = w_fused
                    if module.proj.bias is None:
                        module.proj.bias = nn.Parameter(b_fused)
                    else:
                        module.proj.bias.data = b_fused
                    module.norm = nn.Identity()
                    fused_pairs.append((f"{name}.proj", f"{name}.norm"))

    # Pattern 5: Final norm before head (model.swiftformer.norm or similar)
    # For HuggingFace model: check for top-level norm
    for name, module in named_modules.items():
        if name.endswith('.norm') and isinstance(module, nn.BatchNorm2d):
            # Check if already fused
            already_fused = any(bn == name for _, bn in fused_pairs)
            if not already_fused:
                # This is a standalone BN (like the final norm before head)
                # Cannot fuse - keep as is but note it
                pass

    return fused_pairs


# =============================================================================
# Layer Classification
# =============================================================================

def classify_layer(name, module, layers='linear'):
    """
    Classify each layer for appropriate quantization strategy.

    Args:
        layers: which layer types to quantize:
            'linear'    - only nn.Linear (attn projections + head). Tier 1 only.
            'linear_pw' - nn.Linear + 1×1 PW-Conv (MLP fc1/fc2, point_wise_conv).
                          Tier 1 + Tier 2. Skips DW-Conv and Conv3×3.
            'all'       - everything: Linear + all Conv2d (PW, DW, 3×3).

    Returns:
        'path_a' - Rotation + qfn_b (1×1 PW-Conv, Linear)
        'path_b' - No rotation + qfn_a (DW-Conv, stem/proj 3×3 Conv)
        'skip'   - Don't quantize
    """
    if isinstance(module, nn.Conv2d):
        is_depthwise = (module.groups == module.in_channels and module.groups > 1)
        is_pointwise = (module.kernel_size == (1, 1) and not is_depthwise)

        if layers == 'linear':
            return 'skip'
        elif layers == 'linear_pw':
            if is_pointwise:
                return 'path_a'   # 1×1 PW-Conv: same math as Linear, rotation applies
            else:
                return 'skip'     # DW-Conv and 3×3 Conv: skip
        else:  # 'all'
            if is_depthwise:
                return 'path_b'
            elif is_pointwise:
                return 'path_a'
            else:
                return 'path_b'
    elif isinstance(module, nn.Linear):
        return 'path_a'
    else:
        return 'skip'


def find_quantizable_layers(model, layers='linear'):
    """
    Find all quantizable layers in the model.
    Returns list of (name, module, classification) tuples.
    """
    result = []
    for name, module in model.named_modules():
        cls = classify_layer(name, module, layers=layers)
        if cls != 'skip':
            result.append((name, module, cls))
    return result


# =============================================================================
# Quantization Pipeline
# =============================================================================

def collect_hessians(model, calibration_loader, layers, device):
    """
    Compute per-layer Hessian approximation H = (1/N) sum_i x_i x_i^T
    using forward hooks over calibration images.

    This mirrors opt_sequential()'s add_batch() loop in QuIP-main/opt.py:
    for each layer, hook captures the layer's input activations, accumulates
    H, then post_batch() normalizes by the number of samples seen.

    method.py's add_batch() handles both nn.Linear (reshape + .t()) and
    nn.Conv2d (Unfold → flatten) automatically.

    Returns:
        dict {layer_name: Nearest instance with populated .H}
    """
    model.eval()
    model.to(device)

    # Create one Nearest instance per quantizable layer
    quant_methods = {}
    for name, module, strategy in layers:
        qm = Nearest(module)
        qm.quantizer = Quantizer()
        quant_methods[name] = qm

    # Register forward hooks — each hook calls add_batch on its layer's qm
    handles = []
    def make_hook(qm):
        def hook(module, inp, out):
            qm.add_batch(inp[0].data, out.data)
        return hook

    for name, module, _ in layers:
        handles.append(module.register_forward_hook(make_hook(quant_methods[name])))

    # Forward pass over calibration images (no grad needed)
    n_images = 0
    with torch.no_grad():
        for images, _ in calibration_loader:
            images = images.to(device)
            model(images)
            n_images += images.shape[0]

    for h in handles:
        h.remove()

    print(f"  Hessian collected from {n_images} calibration images")

    # Normalize H by number of samples, then show per-layer H diagonal stats.
    # H_diag[j] = average squared activation of input channel j across calibration.
    # High max/min ratio = some channels are much more "active" than others
    # → exactly what rotation is designed to flatten.
    print(f"\n  {'Layer':<55} {'H_min':>8} {'H_max':>8} {'H_std':>8} {'ratio':>8}")
    print(f"  {'-'*87}")
    for name, qm in quant_methods.items():
        qm.post_batch()
        H_diag = torch.diag(qm.H.float())
        h_min  = H_diag.min().item()
        h_max  = H_diag.max().item()
        h_std  = H_diag.std().item()
        ratio  = h_max / (h_min + 1e-8)
        short_name = name[-53:] if len(name) > 53 else name
        print(f"  {short_name:<55} {h_min:>8.4f} {h_max:>8.4f} {h_std:>8.4f} {ratio:>8.1f}x")

    return quant_methods


def _col_norm_stats(weight):
    """Return (min, max, std, tensor) of per-column L2 norms for a weight tensor."""
    W = weight.data.float()
    if W.dim() > 2:
        W = W.flatten(1)
    col_norms = W.norm(dim=0)
    return col_norms.min().item(), col_norms.max().item(), col_norms.std().item(), col_norms


def ascii_histogram(col_norms, n_bins=8, width=28, label=''):
    """
    Print a compact ASCII bar-chart histogram of column norm values.
    Makes the weight distribution visually inspectable in the terminal.

    Example output:
      Col norms BEFORE rotation [n=224, std=0.2341]:
        0.0312–0.1823 |███                         | 12
        0.1823–0.3334 |████████████████            | 63
        ...
    """
    values = col_norms.float().flatten()
    mn, mx = values.min().item(), values.max().item()
    if mn == mx:
        print(f"  {label}: all values = {mn:.4f}")
        return
    counts = torch.histc(values, bins=n_bins, min=mn, max=mx)
    edges  = torch.linspace(mn, mx, n_bins + 1)
    max_c  = max(counts.max().item(), 1)
    std    = values.std().item()
    print(f"  {label} [n={len(values)}, std={std:.4f}]:")
    for i in range(n_bins):
        bar = int(counts[i].item() / max_c * width)
        lo, hi = edges[i].item(), edges[i+1].item()
        cnt    = int(counts[i].item())
        print(f"    {lo:7.4f}–{hi:7.4f} |{'█' * bar:<{width}}| {cnt}")


def print_model_coverage(model, quantizable):
    """
    Print a table of total vs quantized parameters.

    Helps readers understand what fraction of the model is actually changed
    by quantization and which specific layers are touched.
    """
    total_params = sum(p.numel() for p in model.parameters())
    quant_params = sum(m.weight.numel() for _, m, _ in quantizable)
    pct          = 100.0 * quant_params / total_params

    print(f"\n  ── Model Parameter Coverage {'─'*44}")
    print(f"  {'Total parameters':<35} {total_params:>10,}")
    print(f"  {'Quantized parameters':<35} {quant_params:>10,}  ({pct:.1f}%)")
    print(f"  {'Kept in FP32':<35} {total_params - quant_params:>10,}  ({100-pct:.1f}%)")
    print(f"\n  {'Layer':<55} {'Shape':<22} {'#Params':>9}  Path")
    print(f"  {'─'*95}")
    for name, module, strategy in quantizable:
        short     = name[-53:] if len(name) > 53 else name
        shape_str = '×'.join(str(s) for s in module.weight.shape)
        params    = module.weight.numel()
        path_tag  = 'A (rot+qfn_b)' if strategy == 'path_a' else 'B (qfn_a)'
        print(f"  {short:<55} {shape_str:<22} {params:>9,}  {path_tag}")
    print(f"  {'─'*95}")


def _quantize_one_layer(qm, strategy, wbits, proj_extra,
                        rescale=False, use_real_hessian=False,
                        use_gptq=False, use_rotation=True):
    """
    Run preproc → quantize (fasterquant) for a single layer.

    Pipeline per layer:
      1. [rescale]  diagonal pre-conditioning: balance col magnitudes vs H diagonal
      2. [rotation] W_rot = U @ W @ V^T  — spreads energy evenly across all dims
      3. [GPTQ/RTN] quantize (with sequential error compensation if GPTQ)
      4. [postproc] un-rotate back to original space

    qfn selection:
      'b' — RMS-based symmetric scaling, optimal for normally-distributed weights
            (rotation guarantees ~normal distribution → use with rotation)
      'a' — standard per-channel min-max, works for arbitrary distributions
            (use without rotation, or for path_b DW-Conv layers)
    """
    apply_rescale = rescale and isinstance(qm.layer, nn.Linear)

    # ── Step 1: Column norm distribution BEFORE preproc ──────────────────────
    n_before, x_before, s_before, norms_before = _col_norm_stats(qm.layer.weight)
    print(f"\n  ┌─ Weight distribution BEFORE preproc "
          f"({'rotation will be applied' if strategy == 'path_a' and use_rotation else 'no rotation'})")
    ascii_histogram(norms_before, n_bins=8, width=28, label='Col L2-norms')

    # ── Step 2: preproc (rescale + rotate + dampen H) ────────────────────────
    if strategy == 'path_a':
        # qfn='b' assumes ~normal weight distribution (guaranteed by rotation).
        # Without rotation, use qfn='a' (min-max) since dist is arbitrary.
        qfn = 'b' if use_rotation else 'a'
        qm.quantizer.configure(bits=wbits, perchannel=True, qfn=qfn)
        preproc_gptqH = use_real_hessian or use_gptq   # GPTQ needs Cholesky-stable H
        qm.preproc(
            preproc_gptqH=preproc_gptqH,
            percdamp=0.01,
            preproc_rescale=apply_rescale,
            preproc_proj=use_rotation,
            preproc_proj_extra=proj_extra,
        )
        # ── Print rotation matrix corner (shows near-uniform entries = good incoherence)
        if use_rotation and hasattr(qm, 'projV') and qm.projV is not None:
            V      = qm.projV                       # [M, M] orthogonal rotation matrix
            M      = V.shape[1]
            n_show = min(4, V.shape[0], M)
            ideal  = 1.0 / math.sqrt(M)             # uniform orthogonal → |entry| ≈ 1/√M
            ratio  = V.abs().max().item() / ideal
            print(f"\n  ├─ Rotation matrix V  [{V.shape[0]}×{M}]")
            print(f"  │  Ideal |entry| ≈ 1/√{M} = {ideal:.5f}  "
                  f"│  Actual max|entry| = {V.abs().max().item():.5f}  "
                  f"│  Ratio = {ratio:.2f}×  "
                  f"{'✓ good incoherence' if ratio < 2.5 else '⚠ high incoherence'}")
            print(f"  │  Top-left {n_show}×{n_show} corner (entries near ±{ideal:.4f} = uniform spread):")
            for row in V[:n_show, :n_show].cpu().numpy():
                print(f"  │    [{' '.join(f'{v:+.4f}' for v in row)}]")
    else:
        qm.quantizer.configure(bits=wbits, perchannel=True, qfn='a')
        qm.preproc(
            preproc_gptqH=use_real_hessian or use_gptq,
            percdamp=0.01,
            preproc_rescale=False,
            preproc_proj=False,
        )

    # ── Step 3: Column norm distribution AFTER preproc ───────────────────────
    n_after, x_after, s_after, norms_after = _col_norm_stats(qm.layer.weight)
    if strategy == 'path_a' and use_rotation:
        rot_std_reduction = s_before / (s_after + 1e-8)
        print(f"\n  ├─ Weight distribution AFTER rotation  "
              f"(std reduced {rot_std_reduction:.2f}× — tighter = better for quantization)")
        ascii_histogram(norms_after, n_bins=8, width=28, label='Col L2-norms (rotated)')
    else:
        rot_std_reduction = 1.0
        print(f"  │  [no rotation]  col-norm std={s_after:.4f}  "
              f"(same as before, no change expected)")

    # ── Step 4: Quantize ─────────────────────────────────────────────────────
    algo_label = 'GPTQ (sequential compensation)' if use_gptq else 'RTN (round-to-nearest)'
    print(f"\n  ├─ Quantizing: {wbits}-bit  {algo_label}  qfn={'b (RMS)' if strategy=='path_a' and use_rotation else 'a (min-max)'}")
    qm.fasterquant()   # calls postproc() internally to un-rotate after quantization

    # ── Step 5: Quantization scale summary ───────────────────────────────────
    if hasattr(qm, 'quantizer') and hasattr(qm.quantizer, 'scale') and qm.quantizer.scale is not None:
        sc = qm.quantizer.scale
        if hasattr(sc, 'mean'):
            sc_f = sc.float()
            print(f"  └─ Quant scale  mean={sc_f.mean().item():.5f}  "
                  f"min={sc_f.min().item():.5f}  max={sc_f.max().item():.5f}  "
                  f"(grid step = scale × 1/{2**wbits - 1} per channel)")

    return {
        'error':                  qm.error,
        'time':                   qm.time,
        'rotated_max':            qm.monitor.get('rotated_max', 0.0),
        'spatial_max':            qm.monitor.get('spatial_max', 0.0),
        'col_norm_std_before':    s_before,
        'col_norm_std_after':     s_after,
        'col_norm_std_reduction': rot_std_reduction,
    }


def quantize_model(model, wbits, proj_extra, layers='linear', rescale=False,
                   calibration_loader=None, device='cpu', use_gptq=False,
                   use_rotation=True):
    """
    Quantize eligible layers in the model.

    Args:
        layers:              Which layer types to quantize:
                               'linear'    - nn.Linear only (Tier 1)
                               'linear_pw' - nn.Linear + 1×1 PW-Conv (Tier 1+2)
                               'all'       - all Conv2d + Linear (Tier 1+2+3+4+5)
        rescale:             Diagonal weight-magnitude rescaling before rotation.
        calibration_loader:  If provided, compute real Hessian H from calibration
                             images (one-to-one with QuIP incoherence processing).
                             If None, use H=Identity (data-free).
        device:              Torch device string.
        use_gptq:            If True, use GPTQ sequential column-compensation instead
                             of round-to-nearest. Requires calibration_loader to be
                             meaningful (with H=Identity GPTQ degrades to RTN).

    Returns:
        dict mapping layer_name -> quantization stats
    """
    quantizable = find_quantizable_layers(model, layers=layers)

    path_a_count = sum(1 for _, _, c in quantizable if c == 'path_a')
    path_b_count = sum(1 for _, _, c in quantizable if c == 'path_b')
    mode_label = {'linear': 'linear-only', 'linear_pw': 'linear+pw-conv', 'all': 'all-layers'}.get(layers, layers)
    use_real_hessian = calibration_loader is not None
    quant_algo = 'GPTQ' if use_gptq else 'RTN'
    rot_label  = 'ON' if use_rotation else 'OFF'

    print(f"\nQuantizable layers: {len(quantizable)} total  [{mode_label}]")
    print(f"  Path A (qfn_b): {path_a_count} layers  [rotation={rot_label}]")
    print(f"  Path B (no rotation + qfn_a): {path_b_count} layers")
    print(f"  Hessian mode: {'REAL (calibration data)' if use_real_hessian else 'IDENTITY (data-free)'}")
    print(f"  Quantization algo: {quant_algo}")
    if rescale:
        print(f"  Diagonal rescaling: ON")

    print_model_coverage(model, quantizable)

    # ---- Calibration phase: compute H for all layers simultaneously ----
    if use_real_hessian:
        quant_methods = collect_hessians(model, calibration_loader, quantizable, device)
    else:
        quant_methods = None

    # ---- Quantization phase: one layer at a time ----
    results = {}
    for i, (name, module, strategy) in enumerate(quantizable):
        layer_type = module.__class__.__name__
        w_shape = list(module.weight.shape)
        path_label = "A (rot+qfn_b)" if strategy == 'path_a' else "B (qfn_a)"

        print(f"\n[{i+1}/{len(quantizable)}] {name}")
        print(f"  Type: {layer_type}, Shape: {w_shape}, Path: {path_label}, Algo: {quant_algo}")

        if use_real_hessian:
            qm = quant_methods[name]
            # If switching to GPTQ, wrap in GPTQ class but reuse collected H
            if use_gptq:
                gptq_qm = GPTQ(module)
                gptq_qm.H = qm.H
                gptq_qm.nsamples = qm.nsamples
                gptq_qm.quantizer = Quantizer()
                qm = gptq_qm
        else:
            # H = Identity: treat all weight columns as equally important
            cls = GPTQ if use_gptq else Nearest
            qm = cls(module)
            qm.quantizer = Quantizer()
            qm.H = torch.eye(qm.columns, device=qm.dev, dtype=torch.float64)

        stats = _quantize_one_layer(qm, strategy, wbits, proj_extra,
                                    rescale=rescale,
                                    use_real_hessian=use_real_hessian,
                                    use_gptq=use_gptq,
                                    use_rotation=use_rotation)
        qm.free()

        results[name] = {
            'type':                   layer_type,
            'shape':                  w_shape,
            'strategy':               strategy,
            'bits':                   wbits,
            'hessian':                'real' if use_real_hessian else 'identity',
            'algo':                   quant_algo,
            'error':                  stats['error'],
            'time':                   stats['time'],
            'rotated_max_diff':       stats['rotated_max'],
            'spatial_max_diff':       stats['spatial_max'],
            'col_norm_std_before':    stats['col_norm_std_before'],
            'col_norm_std_after':     stats['col_norm_std_after'],
            'col_norm_std_reduction': stats['col_norm_std_reduction'],
        }

        print(f"  Hessian Error: {stats['error']:.6f}, Time: {stats['time']:.3f}s")
        print(f"  Max spatial diff: {stats['spatial_max']:.6f}")

    return results


# =============================================================================
# Inference & Comparison
# =============================================================================

def run_inference(model, processor, image):
    """Run inference and return logits, predicted class, confidence."""
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        output = model(inputs['pixel_values'])

    logits = output.logits
    probs = torch.softmax(logits, dim=-1)
    pred_idx = logits.argmax(-1).item()
    pred_label = model.config.id2label[pred_idx]
    confidence = probs[0, pred_idx].item()

    top5_probs, top5_indices = torch.topk(probs[0], 5)
    top5 = [(model.config.id2label[idx.item()], prob.item())
            for prob, idx in zip(top5_probs, top5_indices)]

    return logits, pred_label, confidence, top5


def compare_results(fp32_logits, quant_logits, fp32_label, quant_label,
                    fp32_conf, quant_conf, fp32_top5, quant_top5):
    """Print comparison between FP32 and quantized model."""
    print("\n" + "=" * 80)
    print("COMPARISON: FP32 vs QUANTIZED")
    print("=" * 80)

    print(f"\n{'Metric':<30} {'FP32':<25} {'Quantized':<25}")
    print("-" * 80)
    print(f"{'Predicted class':<30} {fp32_label:<25} {quant_label:<25}")
    print(f"{'Confidence':<30} {fp32_conf:<25.4%} {quant_conf:<25.4%}")

    # Logit difference
    logit_diff = (fp32_logits - quant_logits).abs()
    print(f"{'Logit MAE':<30} {logit_diff.mean().item():<25.6f}")
    print(f"{'Logit Max Diff':<30} {logit_diff.max().item():<25.6f}")

    # Cosine similarity of logits
    cos_sim = torch.nn.functional.cosine_similarity(
        fp32_logits.flatten().unsqueeze(0),
        quant_logits.flatten().unsqueeze(0)
    ).item()
    print(f"{'Logit Cosine Similarity':<30} {cos_sim:<25.6f}")

    print(f"\nTop-5 FP32:")
    for i, (label, prob) in enumerate(fp32_top5):
        print(f"  {i+1}. {label}: {prob:.4%}")

    print(f"\nTop-5 Quantized:")
    for i, (label, prob) in enumerate(quant_top5):
        print(f"  {i+1}. {label}: {prob:.4%}")

    match = fp32_label == quant_label
    print(f"\nPrediction match: {'YES' if match else 'NO'}")


# =============================================================================
# Reporting
# =============================================================================

def print_summary(results, wbits, proj_extra):
    """Print quantization summary report."""
    print("\n" + "=" * 80)
    print(f"QUANTIZATION SUMMARY ({wbits}-bit, proj_extra={proj_extra})")
    print("=" * 80)

    path_a = {k: v for k, v in results.items() if v['strategy'] == 'path_a'}
    path_b = {k: v for k, v in results.items() if v['strategy'] == 'path_b'}

    print(f"\nPath A (rotation + qfn_b): {len(path_a)} layers")
    if path_a:
        errors = [v['error'] for v in path_a.values()]
        print(f"  Avg Hessian error: {sum(errors)/len(errors):.6f}")
        print(f"  Max Hessian error: {max(errors):.6f}")
        worst = max(path_a.items(), key=lambda x: x[1]['error'])
        print(f"  Worst layer: {worst[0]} (error={worst[1]['error']:.6f})")

    print(f"\nPath B (no rotation + qfn_a): {len(path_b)} layers")
    if path_b:
        errors = [v['error'] for v in path_b.values()]
        print(f"  Avg Hessian error: {sum(errors)/len(errors):.6f}")
        print(f"  Max Hessian error: {max(errors):.6f}")
        worst = max(path_b.items(), key=lambda x: x[1]['error'])
        print(f"  Worst layer: {worst[0]} (error={worst[1]['error']:.6f})")

    total_time = sum(v['time'] for v in results.values())
    print(f"\nTotal quantization time: {total_time:.2f}s")

    # Top 10 worst layers
    print(f"\nTop 10 highest error layers:")
    print(f"{'Layer':<60} {'Path':<8} {'Error':<12}")
    print("-" * 80)
    sorted_layers = sorted(results.items(), key=lambda x: x[1]['error'], reverse=True)
    for name, stats in sorted_layers[:10]:
        path = "A" if stats['strategy'] == 'path_a' else "B"
        print(f"{name:<60} {path:<8} {stats['error']:.6f}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='SwiftFormer QuIP PTQ')
    parser.add_argument('--wbits', type=int, default=3, choices=[2, 3, 4, 8],
                        help='Number of quantization bits (default: 3)')
    parser.add_argument('--proj_extra', type=int, default=0, choices=[0, 1, 2],
                        help='Butterfly rotation variant: 0=block+permute, '
                             '1=noblock+permute, 2=block+nopermute (default: 0)')
    parser.add_argument('--skip_inference', action='store_true',
                        help='Skip inference comparison (just quantize)')
    args = parser.parse_args()

    print("=" * 80)
    print(f"SwiftFormer QuIP PTQ ({args.wbits}-bit, butterfly variant {args.proj_extra})")
    print("=" * 80)

    # -----------------------------------------------------------------
    # Step 1: Load model
    # -----------------------------------------------------------------
    print("\n[Step 1] Loading SwiftFormer-S from HuggingFace...")
    model_name = 'MBZUAI/swiftformer-s'
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {model_name}")
    print(f"  Parameters: {total_params:,}")

    # -----------------------------------------------------------------
    # Step 2: FP32 baseline inference
    # -----------------------------------------------------------------
    fp32_logits = None
    fp32_label = None
    fp32_conf = None
    fp32_top5 = None
    image = None

    if not args.skip_inference:
        print("\n[Step 2] Running FP32 baseline inference...")
        url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
        image = Image.open(requests.get(url, stream=True).raw)
        fp32_logits, fp32_label, fp32_conf, fp32_top5 = run_inference(
            model, processor, image)
        print(f"  FP32 prediction: {fp32_label} ({fp32_conf:.2%})")
        for i, (label, prob) in enumerate(fp32_top5):
            print(f"    {i+1}. {label}: {prob:.4%}")

    # -----------------------------------------------------------------
    # Step 3: Fuse BatchNorms
    # -----------------------------------------------------------------
    print("\n[Step 3] Fusing BatchNorm layers into Conv...")
    fused_pairs = fuse_model_batchnorms(model)
    print(f"  Fused {len(fused_pairs)} Conv-BN pairs:")
    for conv_name, bn_name in fused_pairs[:10]:
        print(f"    {conv_name} <- {bn_name}")
    if len(fused_pairs) > 10:
        print(f"    ... and {len(fused_pairs) - 10} more")

    # Verify fusion didn't break the model
    if not args.skip_inference:
        print("\n  Verifying BN fusion correctness...")
        fused_logits, fused_label, fused_conf, _ = run_inference(
            model, processor, image)
        fuse_diff = (fp32_logits - fused_logits).abs().max().item()
        print(f"  Max logit diff after fusion: {fuse_diff:.8f}")
        if fuse_diff > 0.01:
            print("  WARNING: BN fusion introduced significant error!")
        else:
            print(f"  BN fusion OK (diff < 0.01)")

    # -----------------------------------------------------------------
    # Step 4: Quantize
    # -----------------------------------------------------------------
    print(f"\n[Step 4] Quantizing model ({args.wbits}-bit)...")
    t_start = time.time()
    results = quantize_model(model, args.wbits, args.proj_extra)
    t_total = time.time() - t_start
    print(f"\nQuantization complete in {t_total:.2f}s")

    # -----------------------------------------------------------------
    # Step 5: Quantized inference
    # -----------------------------------------------------------------
    if not args.skip_inference:
        print("\n[Step 5] Running quantized inference...")
        quant_logits, quant_label, quant_conf, quant_top5 = run_inference(
            model, processor, image)
        print(f"  Quantized prediction: {quant_label} ({quant_conf:.2%})")

        compare_results(fp32_logits, quant_logits, fp32_label, quant_label,
                        fp32_conf, quant_conf, fp32_top5, quant_top5)

    # -----------------------------------------------------------------
    # Step 6: Summary
    # -----------------------------------------------------------------
    print_summary(results, args.wbits, args.proj_extra)

    # Save results
    output_file = f'swiftformer_quip_{args.wbits}bit_proj{args.proj_extra}.json'
    # Convert non-serializable values
    save_results = {}
    for k, v in results.items():
        save_results[k] = {kk: (vv if not isinstance(vv, float) or not (vv != vv) else None)
                           for kk, vv in v.items()}
    with open(output_file, 'w') as f:
        json.dump(save_results, f, indent=2)
    print(f"\nResults saved to {output_file}")

    print("\n" + "=" * 80)
    print("Done!")
    print("=" * 80)


if __name__ == "__main__":
    main()
