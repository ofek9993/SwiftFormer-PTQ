#!/usr/bin/env python3
"""
SwiftFormer Post-Training Quantization Pipeline

Applies QuIP rotation-based PTQ to SwiftFormer-S and evaluates accuracy on
ImageNet-1k.  Mirrors the structure of the original main.py (load → data →
evaluate FP32 → quantize → evaluate quantized) while adding the QuIP
incoherence-processing pipeline.

Two-path quantization strategy:
  Path A: Butterfly rotation + qfn_b  (nn.Linear, 1×1 PW-Conv)
  Path B: No rotation + qfn_a         (DW-Conv, 3×3 Conv)

Supported datasets:
  tiny_imagenet  – free, no auth, auto-downloads (200 classes, 64×64)
  imagenet_local – local val/ folder (1000 classes, best quality)
  imagenet_hf    – HuggingFace imagenet-1k streaming (needs token)

Usage:
    # QuIP + GPTQ on HuggingFace ImageNet-1k, linear+PW-Conv layers:
    python3 swiftformer_ptq.py --method quip --wbits 4 3 --layers linear_pw \\
        --dataset imagenet_hf --hf_token $HF_TOKEN --nsamples 1000 \\
        --calib --gptq --rescale

    # RTN baseline:
    python3 swiftformer_ptq.py --method rtn --wbits 4 3 --layers linear_pw \\
        --dataset imagenet_hf --hf_token $HF_TOKEN --nsamples 1000

    # Tiny ImageNet (no auth required):
    python3 swiftformer_ptq.py --wbits 4 3 --nsamples 200
"""

import os
import argparse
import copy
import json
import math
import random
import time

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import torchvision.datasets as tv_datasets
from transformers import AutoModelForImageClassification
from datasets import load_dataset

from quip import QuantMethod, Quantizer, Nearest, GPTQ

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# =============================================================================
# Dataset utilities  (ImageNet normalization, shared by all modes)
# =============================================================================

def _imagenet_transform():
    return transforms.Compose([
        transforms.Resize(248),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# -----------------------------------------------------------------------------
# Mode 1 – Tiny ImageNet (free, no auth, 200 classes, 64×64 source images)
# -----------------------------------------------------------------------------

class TinyImageNetVal(Dataset):
    """
    Wraps the HuggingFace zh-plus/tiny-imagenet validation split.
    Labels whose wnid is not found in ImageNet-1k get label=-1 and are
    excluded from accuracy computation but still used for logit metrics.
    """
    def __init__(self, hf_dataset, transform, label_map):
        self.data = hf_dataset
        self.transform = transform
        self.label_map = label_map  # tiny_idx (0-199) → imagenet-1k class idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img = self.transform(item['image'].convert('RGB'))
        return img, self.label_map.get(item['label'], -1)


def _build_tiny_label_map(hf_dataset):
    """Map Tiny ImageNet label ints (0-199) to ImageNet-1k class indices."""
    url = ('https://storage.googleapis.com/download.tensorflow.org'
           '/data/imagenet_class_index.json')
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    wnid_to_idx = {v[0]: int(k) for k, v in resp.json().items()}

    wnids = hf_dataset.features['label'].names  # list of 200 wnid strings
    label_map = {i: wnid_to_idx[w] for i, w in enumerate(wnids) if w in wnid_to_idx}
    print(f"  Label mapping: {len(label_map)}/200 Tiny ImageNet classes → ImageNet-1k")
    return label_map


def _build_dataloaders_tiny(args):
    """Load zh-plus/tiny-imagenet; split first half → calib, second half → eval."""
    print('\n[2] Dataset: Tiny ImageNet (zh-plus/tiny-imagenet, auto-download)...')
    ds_full = load_dataset('zh-plus/tiny-imagenet', split='valid')
    label_map = _build_tiny_label_map(ds_full)

    total = len(ds_full)   # 10 000
    half  = total // 2     # 5 000

    transform = _imagenet_transform()

    calib_loader = None
    if args.calib:
        step = max(1, half // args.nsamples_calib)
        calib_idx = list(range(0, half, step))[:args.nsamples_calib]
        print(f'  Calibration : {len(calib_idx)} images (indices 0..{half-1})')
        calib_loader = DataLoader(
            TinyImageNetVal(ds_full.select(calib_idx), transform, label_map),
            batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=False,
        )

    step = max(1, half // args.nsamples)
    eval_idx = list(range(half, total, step))[:args.nsamples]
    print(f'  Evaluation  : {len(eval_idx)} images (indices {half}..{total-1})')
    eval_loader = DataLoader(
        TinyImageNetVal(ds_full.select(eval_idx), transform, label_map),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False,
    )
    return calib_loader, eval_loader, '182/200 Tiny ImageNet classes (64×64 source)'


# -----------------------------------------------------------------------------
# Mode 2 – Local ImageNet (full quality, 1000 classes, no network needed)
# -----------------------------------------------------------------------------

def _build_dataloaders_local(args):
    """
    Load ImageNet from a local directory with standard structure:
      <data_path>/val/n01440764/*.JPEG  ...

    torchvision.datasets.ImageFolder assigns labels as wnid-sorted indices
    (0-999), matching the ILSVRC2012 ordering used by the HF SwiftFormer model.
    """
    val_dir = os.path.join(args.data_path, 'val')
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(
            f"Expected an ImageNet val/ folder at '{val_dir}'.\n"
            f"Pass the ImageNet root directory (parent of val/) with --data_path."
        )

    print(f'\n[2] Dataset: Local ImageNet  ({val_dir})...')
    full_ds = tv_datasets.ImageFolder(val_dir, transform=_imagenet_transform())
    n         = len(full_ds)
    n_classes = len(full_ds.classes)
    print(f'  Found: {n:,} images across {n_classes} classes')
    if n_classes != 1000:
        print(f'  WARNING: expected 1000 classes, found {n_classes}.')

    half = n // 2

    calib_loader = None
    if args.calib:
        step = max(1, half // args.nsamples_calib)
        calib_idx = list(range(0, half, step))[:args.nsamples_calib]
        print(f'  Calibration : {len(calib_idx)} images (indices 0..{half-1})')
        calib_loader = DataLoader(
            Subset(full_ds, calib_idx),
            batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=(args.num_workers > 0),
        )

    step = max(1, (n - half) // args.nsamples)
    eval_idx = list(range(half, n, step))[:args.nsamples]
    print(f'  Evaluation  : {len(eval_idx)} images (indices {half}..{n-1})')
    eval_loader = DataLoader(
        Subset(full_ds, eval_idx),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(args.num_workers > 0),
    )
    return calib_loader, eval_loader, f'Full ImageNet-1k local ({n_classes} classes, direct labels)'


# -----------------------------------------------------------------------------
# Mode 3 – HuggingFace imagenet-1k streaming (1000 classes, needs token)
# -----------------------------------------------------------------------------

class HFImageNetVal(Dataset):
    """
    Wraps a list of pre-fetched HuggingFace imagenet-1k items.
    Labels are standard ILSVRC integers (0-999), matching HF SwiftFormer.
    """
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img   = self.items[idx]['image'].convert('RGB')
        label = self.items[idx]['label']   # already 0-999
        return self.transform(img), label


def _build_dataloaders_hf(args):
    """
    Stream imagenet-1k from HuggingFace (no full download needed).

    Requirements:
      1. Accept dataset terms at https://huggingface.co/datasets/imagenet-1k
      2. Provide a token via --hf_token, $HF_TOKEN env var,
         or `huggingface-cli login`.
    """
    token = (args.hf_token
             or os.environ.get('HF_TOKEN', '')
             or os.environ.get('HUGGINGFACE_TOKEN', '')
             or None)

    print('\n[2] Dataset: HuggingFace imagenet-1k (streaming)...')
    if not token:
        print('  No --hf_token / HF_TOKEN set; trying cached credentials.')

    try:
        ds_stream = load_dataset(
            'ILSVRC/imagenet-1k', split='validation',
            streaming=True, token=token,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load imagenet-1k from HuggingFace: {exc}\n"
            "Make sure you have:\n"
            "  1. Accepted the terms at https://huggingface.co/datasets/ILSVRC/imagenet-1k\n"
            "  2. Provided your token via --hf_token or the HF_TOKEN env var"
        ) from exc

    n_calib = args.nsamples_calib if args.calib else 0
    n_total = n_calib + args.nsamples
    print(f'  Fetching {n_total} images (calib={n_calib}, eval={args.nsamples})...')

    items = []
    for item in tqdm(ds_stream.take(n_total), total=n_total,
                     desc='  Streaming', ncols=80):
        items.append({'image': item['image'], 'label': item['label']})

    transform = _imagenet_transform()

    calib_loader = None
    if args.calib:
        calib_loader = DataLoader(
            HFImageNetVal(items[:n_calib], transform),
            batch_size=args.batch_size, shuffle=False,
            num_workers=0, pin_memory=False,
        )
        print(f'  Calibration : {n_calib} images (items 0..{n_calib-1})')

    eval_loader = DataLoader(
        HFImageNetVal(items[n_calib:], transform),
        batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )
    print(f'  Evaluation  : {args.nsamples} images (items {n_calib}..{n_total-1})')
    return calib_loader, eval_loader, 'Full ImageNet-1k HF streaming (1000 classes, direct labels)'


def build_dataloaders(args):
    """Return (calib_loader_or_None, eval_loader, description_str) for --dataset."""
    if args.dataset == 'tiny_imagenet':
        return _build_dataloaders_tiny(args)
    elif args.dataset == 'imagenet_local':
        if not args.data_path:
            raise ValueError(
                '--data_path is required when using --dataset imagenet_local\n'
                'Example: --data_path /shared_data/imagenet'
            )
        return _build_dataloaders_local(args)
    elif args.dataset == 'imagenet_hf':
        return _build_dataloaders_hf(args)
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')


# =============================================================================
# Layer Classification
# =============================================================================

def classify_layer(name, module, layers='linear'):
    """
    Classify each layer for the appropriate quantization path.

    layers modes:
      'linear'    – only nn.Linear (attn projections + head, Tier 1, ~13% params)
      'linear_pw' – nn.Linear + 1×1 PW-Conv (Tier 1+2, ~92% params)
      'all'       – everything: Linear + all Conv2d (100% params)

    Returns:
      'path_a' – rotation + qfn_b  (nn.Linear and 1×1 PW-Conv)
      'path_b' – no rotation + qfn_a  (DW-Conv, 3×3 Conv)
      'skip'   – keep in FP32
    """
    if isinstance(module, nn.Conv2d):
        is_depthwise = (module.groups == module.in_channels and module.groups > 1)
        is_pointwise = (module.kernel_size == (1, 1) and not is_depthwise)

        if layers == 'linear':
            return 'skip'
        elif layers == 'linear_pw':
            return 'path_a' if is_pointwise else 'skip'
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


def find_quantizable_layers(model, layers='linear', protect_n=0):
    """
    Return list of (name, module, path) tuples for all quantizable layers.

    protect_n: keep the last N PW-Conv layers in FP32 (mixed-precision knob).
               Deep layers (network.6) have the highest quantization error.
    """
    result = []
    for name, module in model.named_modules():
        cls = classify_layer(name, module, layers=layers)
        if cls != 'skip':
            result.append((name, module, cls))

    if protect_n > 0:
        pw_indices = [i for i, (_, m, _) in enumerate(result)
                      if isinstance(m, nn.Conv2d)]
        if pw_indices:
            protected = set(pw_indices[-protect_n:])
            result = [item for i, item in enumerate(result) if i not in protected]
    return result


# =============================================================================
# Hessian Collection & QuIP Quantization
# =============================================================================

def collect_hessians(model, calibration_loader, layers, device):
    """
    Compute per-layer Hessian H = (1/N) Σ x_i x_i^T via forward hooks.

    Mirrors opt_sequential()'s add_batch() loop from the original QuIP codebase.
    quip/method.py handles both nn.Linear and nn.Conv2d (via F.unfold) in add_batch().

    Returns dict {layer_name: Nearest instance with populated .H}
    """
    model.eval()
    model.to(device)

    quant_methods = {}
    for name, module, strategy in layers:
        qm = Nearest(module)
        qm.quantizer = Quantizer()
        quant_methods[name] = qm

    handles = []
    def make_hook(qm):
        def hook(module, inp, out):
            qm.add_batch(inp[0].data, out.data)
        return hook

    for name, module, _ in layers:
        handles.append(module.register_forward_hook(make_hook(quant_methods[name])))

    n_images = 0
    with torch.no_grad():
        for images, _ in calibration_loader:
            images = images.to(device)
            model(images)
            n_images += images.shape[0]

    for h in handles:
        h.remove()

    print(f"  Hessian collected from {n_images} calibration images")

    # H_diag[j] = average squared activation of input channel j.
    # High max/min ratio = outlier channels → what rotation is designed to flatten.
    print(f"\n  {'Layer':<55} {'H_min':>8} {'H_max':>8} {'H_std':>8} {'ratio':>8}")
    print(f"  {'-'*87}")
    for name, qm in quant_methods.items():
        qm.post_batch()
        H_diag = torch.diag(qm.H.float())
        h_min  = H_diag.min().item()
        h_max  = H_diag.max().item()
        h_std  = H_diag.std().item()
        ratio  = h_max / (h_min + 1e-8)
        short  = name[-53:] if len(name) > 53 else name
        print(f"  {short:<55} {h_min:>8.4f} {h_max:>8.4f} {h_std:>8.4f} {ratio:>8.1f}x")

    return quant_methods


def _col_norm_stats(weight):
    """Return (min, max, std, tensor) of per-column L2 norms."""
    W = weight.data.float()
    if W.dim() > 2:
        W = W.flatten(1)
    col_norms = W.norm(dim=0)
    return col_norms.min().item(), col_norms.max().item(), col_norms.std().item(), col_norms


def ascii_histogram(col_norms, n_bins=8, width=28, label=''):
    """Print a compact ASCII histogram of column-norm values."""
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
    """Print a table of total vs quantized parameters."""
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
    Run preproc → quantize for a single layer.

    Per-layer pipeline:
      1. [rescale]   diagonal pre-conditioning: balance col magnitudes vs H diagonal
      2. [rotation]  W_rot = U @ W @ V^T  — spreads energy evenly across dimensions
      3. [GPTQ/RTN]  quantize (with sequential error compensation if GPTQ)
      4. [postproc]  un-rotate back to original weight space

    qfn selection:
      'b' – RMS-based symmetric scaling; optimal after rotation (weights ~normal)
      'a' – per-channel min-max; used without rotation or for path_b layers
    """
    apply_rescale = rescale and isinstance(qm.layer, nn.Linear)

    n_before, x_before, s_before, norms_before = _col_norm_stats(qm.layer.weight)
    print(f"\n  ┌─ Weight distribution BEFORE preproc "
          f"({'rotation will be applied' if strategy == 'path_a' and use_rotation else 'no rotation'})")
    ascii_histogram(norms_before, n_bins=8, width=28, label='Col L2-norms')

    if strategy == 'path_a':
        qfn = 'b' if use_rotation else 'a'
        qm.quantizer.configure(bits=wbits, perchannel=True, qfn=qfn)
        qm.preproc(
            preproc_gptqH=use_real_hessian or use_gptq,
            percdamp=0.01,
            preproc_rescale=apply_rescale,
            preproc_proj=use_rotation,
            preproc_proj_extra=proj_extra,
        )
        if use_rotation and hasattr(qm, 'projV') and qm.projV is not None:
            V      = qm.projV
            M      = V.shape[1]
            n_show = min(4, V.shape[0], M)
            ideal  = 1.0 / math.sqrt(M)
            ratio  = V.abs().max().item() / ideal
            print(f"\n  ├─ Rotation matrix V  [{V.shape[0]}×{M}]")
            print(f"  │  Ideal |entry| ≈ 1/√{M} = {ideal:.5f}  "
                  f"│  Actual max = {V.abs().max().item():.5f}  "
                  f"│  Ratio = {ratio:.2f}×  "
                  f"{'✓ good incoherence' if ratio < 2.5 else '⚠ high incoherence'}")
            print(f"  │  Top-left {n_show}×{n_show} corner:")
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

    n_after, x_after, s_after, norms_after = _col_norm_stats(qm.layer.weight)
    if strategy == 'path_a' and use_rotation:
        rot_std_reduction = s_before / (s_after + 1e-8)
        print(f"\n  ├─ Weight distribution AFTER rotation  "
              f"(std reduced {rot_std_reduction:.2f}× — tighter = better)")
        ascii_histogram(norms_after, n_bins=8, width=28, label='Col L2-norms (rotated)')
    else:
        rot_std_reduction = 1.0
        print(f"  │  [no rotation]  col-norm std={s_after:.4f}")

    algo_label = 'GPTQ (sequential compensation)' if use_gptq else 'RTN (round-to-nearest)'
    print(f"\n  ├─ Quantizing: {wbits}-bit  {algo_label}  "
          f"qfn={'b (RMS)' if strategy == 'path_a' and use_rotation else 'a (min-max)'}")
    qm.fasterquant()

    if hasattr(qm, 'quantizer') and hasattr(qm.quantizer, 'scale') and qm.quantizer.scale is not None:
        sc = qm.quantizer.scale
        if hasattr(sc, 'mean'):
            sc_f = sc.float()
            print(f"  └─ Quant scale  mean={sc_f.mean().item():.5f}  "
                  f"min={sc_f.min().item():.5f}  max={sc_f.max().item():.5f}")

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
                   use_rotation=True, protect_n=0):
    """
    Quantize eligible layers of the model in-place.

    Args:
        layers:             'linear' | 'linear_pw' | 'all'
        rescale:            Diagonal weight-magnitude pre-conditioning.
        calibration_loader: If given, compute real Hessian H from calibration images.
                            If None, use H=Identity (data-free mode).
        use_gptq:           Sequential column-wise error compensation.
        protect_n:          Keep last N PW-Conv layers in FP32 (mixed-precision).

    Returns:
        dict mapping layer_name → per-layer quantization stats
    """
    quantizable = find_quantizable_layers(model, layers=layers, protect_n=protect_n)

    path_a_count = sum(1 for _, _, c in quantizable if c == 'path_a')
    path_b_count = sum(1 for _, _, c in quantizable if c == 'path_b')
    mode_label = {'linear': 'linear-only', 'linear_pw': 'linear+pw-conv',
                  'all': 'all-layers'}.get(layers, layers)
    use_real_hessian = calibration_loader is not None

    print(f"\nQuantizable layers: {len(quantizable)} total  [{mode_label}]")
    print(f"  Path A (qfn_b): {path_a_count} layers  [rotation={'ON' if use_rotation else 'OFF'}]")
    print(f"  Path B (no rotation + qfn_a): {path_b_count} layers")
    print(f"  Hessian: {'REAL (calibration data)' if use_real_hessian else 'IDENTITY (data-free)'}")
    print(f"  Algorithm: {'GPTQ' if use_gptq else 'RTN'}")
    if rescale:
        print(f"  Diagonal rescaling: ON")

    print_model_coverage(model, quantizable)

    if use_real_hessian:
        quant_methods = collect_hessians(model, calibration_loader, quantizable, device)
    else:
        quant_methods = None

    results = {}
    for i, (name, module, strategy) in enumerate(quantizable):
        layer_type = module.__class__.__name__
        w_shape    = list(module.weight.shape)
        path_label = "A (rot+qfn_b)" if strategy == 'path_a' else "B (qfn_a)"

        print(f"\n[{i+1}/{len(quantizable)}] {name}")
        print(f"  Type: {layer_type}, Shape: {w_shape}, Path: {path_label}, "
              f"Algo: {'GPTQ' if use_gptq else 'RTN'}")

        if use_real_hessian:
            qm = quant_methods[name]
            if use_gptq:
                gptq_qm = GPTQ(module)
                gptq_qm.H        = qm.H
                gptq_qm.nsamples = qm.nsamples
                gptq_qm.quantizer = Quantizer()
                qm = gptq_qm
        else:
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
            'algo':                   'GPTQ' if use_gptq else 'RTN',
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
# RTN Baseline
# =============================================================================

def quantize_model_rtn(model, wbits, layers='linear', protect_n=0):
    """
    Round-To-Nearest weight quantization — the simplest PTQ baseline.

    Per-channel symmetric min-max (qfn='a') applied directly to weights.
    No rotation, no Hessian, no calibration data.
    Uses the same Quantizer as QuIP for a fair comparison.
    """
    quantizable = find_quantizable_layers(model, layers=layers, protect_n=protect_n)
    print(f"\n  RTN: {len(quantizable)} layers at {wbits}-bit (per-channel symmetric, qfn=a)"
          + (f"  [protecting last {protect_n} PW layers]" if protect_n > 0 else ""))

    for name, module, _ in quantizable:
        W = module.weight.data.clone()
        q = Quantizer()
        q.configure(bits=wbits, perchannel=True, sym=True, qfn='a')
        q.find_params(W, weight=True)
        module.weight.data = q.quantize(W).to(W.dtype)

    print(f"  RTN done.")


# =============================================================================
# Evaluation & Metrics
# =============================================================================

@torch.no_grad()
def evaluate(model, loader, device, desc="Evaluating"):
    """
    Run inference on the full dataloader.

    Returns:
        all_logits : FloatTensor [N, 1000]
        accuracy   : float Top-1 (computed only on samples with valid labels ≥ 0)
    """
    model.eval()
    model.to(device)

    all_logits   = []
    correct      = 0
    total_valid  = 0

    for images, labels in tqdm(loader, desc=desc, ncols=80):
        images = images.to(device)
        logits = model(images).logits.cpu()
        all_logits.append(logits)

        valid = labels >= 0
        if valid.any():
            preds = logits.argmax(dim=-1)
            correct     += (preds[valid] == labels[valid]).sum().item()
            total_valid += valid.sum().item()

    all_logits = torch.cat(all_logits, dim=0)
    accuracy   = correct / total_valid if total_valid > 0 else 0.0
    return all_logits, accuracy


def compute_metrics(fp32_logits, quant_logits, fp32_acc, quant_acc):
    """Compare FP32 and quantized logit tensors [N, 1000]. Returns metrics dict."""
    diff = fp32_logits - quant_logits

    mae      = diff.abs().mean().item()
    max_diff = diff.abs().max().item()
    cos_sim  = F.cosine_similarity(fp32_logits, quant_logits, dim=-1).mean().item()

    fp32_log_probs = F.log_softmax(fp32_logits.float(), dim=-1)
    quant_probs    = F.softmax(quant_logits.float(), dim=-1)
    kl_div = F.kl_div(fp32_log_probs, quant_probs, reduction='batchmean').item()

    fp32_preds  = fp32_logits.argmax(dim=-1)
    quant_preds = quant_logits.argmax(dim=-1)
    top1_consistency = (fp32_preds == quant_preds).float().mean().item()

    quant_top5   = quant_logits.topk(5, dim=-1).indices
    top5_consistency = (quant_top5 == fp32_preds.unsqueeze(1)).any(dim=1).float().mean().item()

    return {
        'fp32_accuracy':     fp32_acc,
        'quant_accuracy':    quant_acc,
        'accuracy_drop':     fp32_acc - quant_acc,
        'logit_mae':         mae,
        'logit_max_diff':    max_diff,
        'cosine_similarity': cos_sim,
        'kl_divergence':     kl_div,
        'top1_consistency':  top1_consistency,
        'top5_consistency':  top5_consistency,
    }


def print_metrics(metrics, wbits, method_label='QuIP'):
    print(f"\n{'='*68}")
    print(f"  RESULTS: {wbits}-bit {method_label}")
    print(f"{'='*68}")
    print(f"  Top-1 Accuracy:     FP32 {metrics['fp32_accuracy']:.2%}  →  "
          f"Quantized {metrics['quant_accuracy']:.2%}  "
          f"(drop: {metrics['accuracy_drop']:.2%})")
    print(f"  Top-1 Consistency:  {metrics['top1_consistency']:.2%}")
    print(f"  Top-5 Consistency:  {metrics['top5_consistency']:.2%}")
    print(f"  Logit MAE:          {metrics['logit_mae']:.6f}")
    print(f"  Logit Max Diff:     {metrics['logit_max_diff']:.6f}")
    print(f"  Cosine Similarity:  {metrics['cosine_similarity']:.6f}  (1.0 = identical)")
    print(f"  KL Divergence:      {metrics['kl_divergence']:.6f}  (0.0 = identical)")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='SwiftFormer Post-Training Quantization Pipeline',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # ---- quantization ----
    parser.add_argument('--method', type=str, default='quip',
                        choices=['quip', 'rtn'],
                        help='Quantization method:\n'
                             '  quip – rotation + Hessian incoherence processing\n'
                             '  rtn  – Round-To-Nearest baseline (no rotation, no calibration)')
    parser.add_argument('--wbits', type=int, nargs='+', default=[4, 3],
                        help='Bit widths to evaluate, e.g. --wbits 4 3 2  (default: 4 3)')
    parser.add_argument('--layers', type=str, default='linear',
                        choices=['linear', 'linear_pw', 'all'],
                        help='Which layers to quantize:\n'
                             '  linear    – nn.Linear only (attn + head, ~13%% params)\n'
                             '  linear_pw – nn.Linear + 1×1 PW-Conv (~92%% params)\n'
                             '  all       – everything including DW-Conv / Conv3×3')
    parser.add_argument('--proj_extra', type=int, default=0, choices=[0, 1, 2],
                        help='Butterfly rotation variant (default: 0)')
    parser.add_argument('--gptq', action='store_true',
                        help='Use GPTQ sequential column compensation instead of RTN.\n'
                             'Significantly reduces error at 3-bit and below.')
    parser.add_argument('--no_rot', action='store_true',
                        help='Disable butterfly rotation (isolate GPTQ contribution).')
    parser.add_argument('--rescale', action='store_true',
                        help='Diagonal weight-magnitude rescaling before rotation.')
    parser.add_argument('--calib', action='store_true',
                        help='Compute real per-layer Hessian from calibration images.\n'
                             'Without this flag, H=Identity (data-free).')
    parser.add_argument('--nsamples_calib', type=int, default=128,
                        help='Calibration images for Hessian (default: 128).')
    parser.add_argument('--protect_boundary_pw', type=int, default=0, metavar='N',
                        help='Keep last N PW-Conv layers in FP32 (mixed-precision).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed — ensures identical rotations across bit-widths.')
    # ---- dataset ----
    parser.add_argument('--dataset', type=str, default='tiny_imagenet',
                        choices=['tiny_imagenet', 'imagenet_local', 'imagenet_hf'],
                        help='Dataset:\n'
                             '  tiny_imagenet  – free, auto-downloads [default]\n'
                             '  imagenet_local – local val/ folder; set --data_path\n'
                             '  imagenet_hf    – HF streaming; needs --hf_token')
    parser.add_argument('--data_path', type=str, default='',
                        help='ImageNet root (parent of val/); used with imagenet_local.')
    parser.add_argument('--hf_token', type=str, default='',
                        help='HuggingFace token; used with imagenet_hf.')
    parser.add_argument('--nsamples', type=int, default=200,
                        help='Evaluation images (default: 200).')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader workers (default 0 = safe in Docker).')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=str, default='',
                        help='Directory to write result JSON files into. '
                             'Defaults to current working directory.')

    args = parser.parse_args()

    print('=' * 68)
    print('SwiftFormer Post-Training Quantization Pipeline')
    print('=' * 68)
    print(f'  Method      : {args.method.upper()}')
    print(f'  Bit widths  : {args.wbits}')
    print(f'  Layers      : {args.layers}')
    print(f'  Samples     : {args.nsamples}')
    print(f'  Device      : {args.device}')
    if args.method == 'quip':
        print(f'  GPTQ        : {args.gptq}')
        print(f'  Rotation    : {not args.no_rot}')
        print(f'  Rescale     : {args.rescale}')
        print(f'  Calibration : {args.calib} (n={args.nsamples_calib})')
        print(f'  Seed        : {args.seed}')
    print(f'  Dataset     : {args.dataset}')

    # -------------------------------------------------------------------------
    # [1] Load model
    # -------------------------------------------------------------------------
    print('\n[1] Loading SwiftFormer-S from HuggingFace...')
    model_name = 'MBZUAI/swiftformer-s'
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Parameters: {n_params:,}')

    # -------------------------------------------------------------------------
    # [2] Build dataset
    # -------------------------------------------------------------------------
    if args.method == 'rtn' and args.calib:
        print('  (RTN does not use calibration data — skipping calib loader)')
        args.calib = False
    calib_loader, loader, dataset_desc = build_dataloaders(args)
    print(f'  → {dataset_desc}')

    # -------------------------------------------------------------------------
    # [3] FP32 baseline
    # -------------------------------------------------------------------------
    print('\n[3] Running FP32 baseline...')
    fp32_logits, fp32_acc = evaluate(
        copy.deepcopy(model), loader, args.device, desc='  FP32')
    print(f'  FP32 Top-1 Accuracy: {fp32_acc:.2%}')

    # -------------------------------------------------------------------------
    # [4] Quantize + evaluate at each bit-width
    # -------------------------------------------------------------------------
    all_results = {
        'model':            model_name,
        'method':           args.method,
        'dataset':          args.dataset,
        'nsamples':         args.nsamples,
        'layers':           args.layers,
        'fp32_accuracy':    fp32_acc,
        'bitwidth_results': {},
    }
    if args.method == 'quip':
        all_results.update({
            'proj_extra':      args.proj_extra,
            'gptq':            args.gptq,
            'rescale':         args.rescale,
            'calib':           args.calib,
            'seed':            args.seed,
            'nsamples_calib':  args.nsamples_calib if args.calib else 0,
        })

    all_layer_stats = {}
    method_label    = args.method.upper()

    for wbits in args.wbits:
        mode_str = {'linear': 'linear-only', 'linear_pw': 'linear+pw-conv',
                    'all': 'all-layers'}[args.layers]
        print(f'\n[4] Quantizing to {wbits}-bit  [{method_label}, {mode_str}]...')

        quant_model = copy.deepcopy(model)
        quant_model.eval()

        t0 = time.time()
        if args.method == 'rtn':
            quantize_model_rtn(quant_model, wbits, layers=args.layers,
                               protect_n=args.protect_boundary_pw)
        else:  # quip
            # Reset seed so all bit-widths use identical butterfly rotation matrices.
            torch.manual_seed(args.seed)
            random.seed(args.seed)
            np.random.seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)

            layer_stats = quantize_model(
                quant_model, wbits, args.proj_extra,
                layers=args.layers, rescale=args.rescale,
                calibration_loader=calib_loader, device=args.device,
                use_gptq=args.gptq, use_rotation=not args.no_rot,
                protect_n=args.protect_boundary_pw,
            )
            all_layer_stats[str(wbits)] = layer_stats

        print(f'  Quantization time: {time.time() - t0:.1f}s')

        quant_logits, quant_acc = evaluate(
            quant_model, loader, args.device, desc=f'  {wbits}-bit')

        metrics = compute_metrics(fp32_logits, quant_logits, fp32_acc, quant_acc)
        print_metrics(metrics, wbits, method_label=method_label)
        all_results['bitwidth_results'][str(wbits)] = metrics

        del quant_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [5] Summary table
    # -------------------------------------------------------------------------
    print(f'\n{"="*68}')
    print(f'SUMMARY  [{method_label}]')
    print(f'{"="*68}')
    header = (f'{"Bits":<6} {"FP32 Acc":<12} {"Q Acc":<12} {"Drop":<10} '
              f'{"Top-1 Cons":<13} {"KL Div":<12} {"CosSim":<10}')
    print(header)
    print('-' * 68)
    for wbits_str, m in all_results['bitwidth_results'].items():
        print(f'{wbits_str:<6} '
              f'{m["fp32_accuracy"]:<12.2%} '
              f'{m["quant_accuracy"]:<12.2%} '
              f'{m["accuracy_drop"]:<10.2%} '
              f'{m["top1_consistency"]:<13.2%} '
              f'{m["kl_divergence"]:<12.6f} '
              f'{m["cosine_similarity"]:<10.6f}')

    # -------------------------------------------------------------------------
    # [6] Save results
    # -------------------------------------------------------------------------
    mode_tag    = {'linear': 'linearonly', 'linear_pw': 'linearpw',
                   'all': 'alllayers'}[args.layers]
    ds_tag      = {'tiny_imagenet': 'tiny', 'imagenet_local': 'in1k',
                   'imagenet_hf': 'in1khf'}[args.dataset]
    protect_tag = f'_protect{args.protect_boundary_pw}' if args.protect_boundary_pw > 0 else ''

    if args.method == 'rtn':
        fname = (f'eval_results_{ds_tag}_rtn_{mode_tag}'
                 f'{protect_tag}_n{args.nsamples}.json')
    else:
        rescale_tag = '_rescale' if args.rescale else ''
        calib_tag   = f'_calib{args.nsamples_calib}' if args.calib else '_datafree'
        gptq_tag    = '_gptq' if args.gptq else '_rtn'
        rot_tag     = '_norot' if args.no_rot else ''
        fname = (f'eval_results_{ds_tag}_quip_{mode_tag}'
                 f'{gptq_tag}{rot_tag}{calib_tag}{rescale_tag}'
                 f'{protect_tag}_n{args.nsamples}.json')

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = os.path.join(args.output_dir, fname)
    else:
        output_file = fname

    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nResults saved to {output_file}')

    if all_layer_stats:
        layer_stats_file = output_file.replace('.json', '_layers.json')
        with open(layer_stats_file, 'w') as f:
            json.dump(all_layer_stats, f, indent=2)
        print(f'Layer stats  saved to {layer_stats_file}')

    print('\n' + '=' * 68)
    print('Done!')
    print('=' * 68)


if __name__ == '__main__':
    main()
