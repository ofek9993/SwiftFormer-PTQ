#!/usr/bin/env python3
"""
SwiftFormer Quantization Evaluation Pipeline

Supports three evaluation datasets:
  tiny_imagenet  - free, no auth, auto-downloads (200 classes, 64x64 images)
  imagenet_local - local full ImageNet val/ folder (1000 classes, best quality)
  imagenet_hf    - HuggingFace imagenet-1k streaming (1000 classes, needs token)

Runs FP32 baseline inference, applies QuIP quantization at each requested bit-width,
then reports:
  - Top-1 accuracy (FP32 vs quantized)
  - Accuracy drop
  - Logit MAE / Max Diff
  - Cosine similarity
  - KL divergence (output distribution shift)
  - Top-1 / Top-5 prediction consistency

Usage:
    # Tiny ImageNet (default, no auth):
    python3 swiftformer_eval_pipeline.py --wbits 4 3 --nsamples 200

    # Local ImageNet (best quality):
    python3 swiftformer_eval_pipeline.py --dataset imagenet_local \\
        --data_path /path/to/imagenet --nsamples 1000 --num_workers 4

    # HuggingFace imagenet-1k (streaming, needs approved access + token):
    python3 swiftformer_eval_pipeline.py --dataset imagenet_hf \\
        --hf_token hf_xxx --nsamples 500
"""

import sys
import os
import argparse
import copy
import json
import time

import random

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

# QuIP + PTQ utilities (near.py/method.py/quant.py copied into /workspace)
sys.path.insert(0, '/workspace')
from swiftformer_quip_ptq import fuse_model_batchnorms, quantize_model, find_quantizable_layers
from quant import Quantizer
from near import Nearest

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# =============================================================================
# Shared transform (ImageNet normalization, used by all dataset modes)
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


# =============================================================================
# Mode 1 – Tiny ImageNet (free, no auth, 200 classes, 64×64 source images)
# =============================================================================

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


# =============================================================================
# Mode 2 – Local ImageNet (full quality, 1000 classes, no network needed)
# =============================================================================

def _build_dataloaders_local(args):
    """
    Load ImageNet from a local directory with standard structure:
      <data_path>/val/n01440764/*.JPEG
      <data_path>/val/n01443537/*.JPEG  ...

    torchvision.datasets.ImageFolder assigns labels as wnid-sorted indices
    (0-999), which matches the standard ILSVRC2012 ordering used by the HF
    SwiftFormer model.  No label remapping is required.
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
        print(f'  WARNING: expected 1000 classes, found {n_classes}; '
              f'labels may not match model indices.')

    # Non-overlapping split: first half → calibration pool, second half → eval pool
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


# =============================================================================
# Mode 3 – HuggingFace imagenet-1k streaming (1000 classes, needs token)
# =============================================================================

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

    We fetch (nsamples_calib + nsamples) items sequentially:
      first nsamples_calib → calibration
      next  nsamples        → evaluation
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
            "  2. Provided your token via --hf_token or the HF_TOKEN env var\n"
            "     (or run:  huggingface-cli login)"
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


# =============================================================================
# Dataset dispatcher
# =============================================================================

def build_dataloaders(args):
    """
    Return (calib_loader_or_None, eval_loader, description_str) for --dataset.
    """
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
# RTN (Round-To-Nearest) quantization baseline
# =============================================================================

def quantize_model_rtn(model, wbits, layers='linear'):
    """
    Round-To-Nearest weight quantization — the simplest PTQ baseline.

    Per-channel symmetric min-max (qfn='a') applied directly to weights.
    No rotation, no Hessian, no calibration data needed.
    Uses the same Quantizer infrastructure as QuIP for a fair comparison.
    """
    quantizable = find_quantizable_layers(model, layers=layers)
    print(f"\n  RTN: {len(quantizable)} layers to quantize at {wbits}-bit "
          f"(per-channel symmetric, qfn=a)")

    for name, module, _ in quantizable:
        W = module.weight.data.clone()
        q = Quantizer()
        q.configure(bits=wbits, perchannel=True, sym=True, qfn='a')
        q.find_params(W, weight=True)
        module.weight.data = q.quantize(W).to(W.dtype)

    print(f"  RTN done.")


# =============================================================================
# Evaluation
# =============================================================================

@torch.no_grad()
def evaluate(model, loader, device, desc="Evaluating"):
    """
    Run inference on the full dataloader.

    Returns:
        all_logits : FloatTensor [N, 1000]
        accuracy   : float (Top-1, computed only on samples with valid labels)
    """
    model.eval()
    model.to(device)

    all_logits = []
    correct = 0
    total_valid = 0

    for images, labels in tqdm(loader, desc=desc, ncols=80):
        images = images.to(device)
        logits = model(images).logits.cpu()
        all_logits.append(logits)

        valid = labels >= 0
        if valid.any():
            preds = logits.argmax(dim=-1)
            correct += (preds[valid] == labels[valid]).sum().item()
            total_valid += valid.sum().item()

    all_logits = torch.cat(all_logits, dim=0)   # [N, 1000]
    accuracy = correct / total_valid if total_valid > 0 else 0.0
    return all_logits, accuracy


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(fp32_logits, quant_logits, fp32_acc, quant_acc):
    """
    Compare FP32 and quantized logit tensors [N, 1000].

    Returns a dict with all quantization quality metrics.
    """
    diff = fp32_logits - quant_logits

    # --- Logit-level ---
    mae = diff.abs().mean().item()
    max_diff = diff.abs().max().item()

    # Cosine similarity: per sample, then average
    cos_sim = F.cosine_similarity(fp32_logits, quant_logits, dim=-1).mean().item()

    # KL divergence KL(quant || fp32):
    #   measures how much the quantized distribution diverges from FP32
    #   F.kl_div(log_P, Q) = KL(Q || P)  →  pass log(fp32) and softmax(quant)
    fp32_log_probs  = F.log_softmax(fp32_logits.float(), dim=-1)
    quant_probs     = F.softmax(quant_logits.float(), dim=-1)
    kl_div = F.kl_div(fp32_log_probs, quant_probs, reduction='batchmean').item()

    # Prediction consistency
    fp32_preds  = fp32_logits.argmax(dim=-1)
    quant_preds = quant_logits.argmax(dim=-1)
    top1_consistency = (fp32_preds == quant_preds).float().mean().item()

    # Top-5 consistency: FP32 Top-1 is within quantized Top-5
    quant_top5 = quant_logits.topk(5, dim=-1).indices   # [N, 5]
    top5_match = (quant_top5 == fp32_preds.unsqueeze(1)).any(dim=1).float().mean().item()

    return {
        'fp32_accuracy':      fp32_acc,
        'quant_accuracy':     quant_acc,
        'accuracy_drop':      fp32_acc - quant_acc,
        'logit_mae':          mae,
        'logit_max_diff':     max_diff,
        'cosine_similarity':  cos_sim,
        'kl_divergence':      kl_div,
        'top1_consistency':   top1_consistency,
        'top5_consistency':   top5_match,
    }


def print_metrics(metrics, wbits, method_label='QuIP'):
    print(f"\n{'='*68}")
    print(f"  RESULTS: {wbits}-bit {method_label}")
    print(f"{'='*68}")
    print(f"  Top-1 Accuracy:     FP32 {metrics['fp32_accuracy']:.2%}  →  "
          f"Quantized {metrics['quant_accuracy']:.2%}  "
          f"(drop: {metrics['accuracy_drop']:.2%})")
    print(f"  Top-1 Consistency:  {metrics['top1_consistency']:.2%}  "
          f"(quantized agrees with FP32 prediction)")
    print(f"  Top-5 Consistency:  {metrics['top5_consistency']:.2%}")
    print(f"  Logit MAE:          {metrics['logit_mae']:.6f}")
    print(f"  Logit Max Diff:     {metrics['logit_max_diff']:.6f}")
    print(f"  Cosine Similarity:  {metrics['cosine_similarity']:.6f}  (1.0 = identical)")
    print(f"  KL Divergence:      {metrics['kl_divergence']:.6f}  (0.0 = identical)")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='SwiftFormer QuIP Evaluation Pipeline')
    parser.add_argument('--method', type=str, default='quip',
                        choices=['quip', 'rtn'],
                        help='Quantization method: quip (rotation+Hessian) or '
                             'rtn (Round-To-Nearest, per-channel symmetric qfn_a, '
                             'no rotation, no calibration). Default: quip')
    parser.add_argument('--wbits', type=int, nargs='+', default=[4, 3],
                        help='Bit widths to evaluate (default: 4 3)')
    parser.add_argument('--layers', type=str, default='linear',
                        choices=['linear', 'linear_pw', 'all'],
                        help=(
                            'Which layers to quantize:\n'
                            '  linear    – nn.Linear only: attn projections + head (Tier 1, 13%% params)\n'
                            '  linear_pw – nn.Linear + 1×1 PW-Conv MLP layers (Tier 1+2, ~96%% params)\n'
                            '  all       – everything including DW-Conv and Conv3×3 (100%% params)'
                        ))
    parser.add_argument('--proj_extra', type=int, default=0, choices=[0, 1, 2],
                        help='Butterfly rotation variant (default: 0)')
    parser.add_argument('--nsamples', type=int, default=200,
                        help='Number of validation images (default: 200, max: 10000)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--gptq', action='store_true',
                        help='Use GPTQ sequential column-compensation instead of '
                             'round-to-nearest. Significantly reduces quantization '
                             'error, especially at 3-bit and 2-bit. Requires --calib '
                             'to be meaningful (with H=Identity it degrades to RTN).')
    parser.add_argument('--no_rot', action='store_true',
                        help='Disable butterfly rotation (incoherence preprocessing). '
                             'Useful to isolate the contribution of GPTQ vs rotation: '
                             'run once with --gptq, once with --gptq --no_rot, compare.')
    parser.add_argument('--rescale', action='store_true',
                        help='Apply diagonal weight-magnitude rescaling before rotation. '
                             'With --calib: uses real H diagonal. '
                             'Without --calib: data-free, scale ∝ 1/||col||.')
    parser.add_argument('--calib', action='store_true',
                        help='Use real calibration data to compute per-layer Hessian H '
                             '(one-to-one with QuIP incoherence processing). '
                             'Without this flag, H=Identity (data-free).')
    parser.add_argument('--nsamples_calib', type=int, default=128,
                        help='Number of calibration images for Hessian estimation '
                             '(default: 128, only used with --calib).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (butterfly rotations). '
                             'Ensures all bit-widths use the same rotation matrices.')
    # ---- dataset selection ----
    parser.add_argument('--dataset', type=str, default='tiny_imagenet',
                        choices=['tiny_imagenet', 'imagenet_local', 'imagenet_hf'],
                        help=(
                            'Dataset to use for evaluation:\n'
                            '  tiny_imagenet  – free, no auth, auto-downloads '
                            '(200 classes, 64×64 source images) [default]\n'
                            '  imagenet_local – local val/ folder, full 1000 classes, '
                            'best quality; set --data_path\n'
                            '  imagenet_hf    – HF imagenet-1k streaming, full 1000 '
                            'classes; needs accepted terms + --hf_token'
                        ))
    parser.add_argument('--data_path', type=str, default='',
                        help='Root directory of local ImageNet '
                             '(parent of val/; used with --dataset imagenet_local).')
    parser.add_argument('--hf_token', type=str, default='',
                        help='HuggingFace access token '
                             '(used with --dataset imagenet_hf; '
                             'also reads $HF_TOKEN env var).')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader worker processes '
                             '(default 0 = safe in Docker; set 4+ for local ImageNet).')
    args = parser.parse_args()

    print('=' * 68)
    print('SwiftFormer Quantization Evaluation Pipeline')
    print('=' * 68)
    print(f'  Method      : {args.method.upper()}')
    print(f'  Bit widths  : {args.wbits}')
    print(f'  Samples     : {args.nsamples}')
    print(f'  Device      : {args.device}')
    print(f'  layers      : {args.layers}')
    if args.method == 'quip':
        print(f'  proj_extra  : {args.proj_extra}')
        print(f'  gptq        : {args.gptq}')
        print(f'  rotation    : {not args.no_rot}')
        print(f'  rescale     : {args.rescale}')
        print(f'  calib       : {args.calib} (nsamples_calib={args.nsamples_calib})')
        print(f'  seed        : {args.seed}')
    print(f'  dataset     : {args.dataset}')
    if args.dataset == 'imagenet_local':
        print(f'  data_path   : {args.data_path}')
    print(f'  num_workers : {args.num_workers}')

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
    # RTN needs no calibration data — suppress it to save time/bandwidth.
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
        'model': model_name,
        'method': args.method,
        'dataset': args.dataset,
        'nsamples': args.nsamples,
        'layers': args.layers,
        'fp32_accuracy': fp32_acc,
        'bitwidth_results': {},
    }
    all_layer_stats = {}   # per-bit layer stats, saved as companion _layers.json
    if args.method == 'quip':
        all_results.update({
            'proj_extra': args.proj_extra,
            'gptq': args.gptq,
            'rescale': args.rescale,
            'calib': args.calib,
            'seed': args.seed,
            'nsamples_calib': args.nsamples_calib if args.calib else 0,
        })

    method_label = args.method.upper()

    for wbits in args.wbits:
        mode_str = {'linear': 'linear-only', 'linear_pw': 'linear+pw-conv', 'all': 'all-layers'}[args.layers]
        print(f'\n[4] Quantizing to {wbits}-bit  [{method_label}, {mode_str}]...')

        quant_model = copy.deepcopy(model)
        quant_model.eval()

        t0 = time.time()
        if args.method == 'rtn':
            # RTN: per-channel symmetric min-max (qfn_a), no rotation, no calibration.
            quantize_model_rtn(quant_model, wbits, layers=args.layers)

        else:  # quip
            # Fuse BatchNorm before QuIP (needed for Conv2d quantization)
            fused_pairs = fuse_model_batchnorms(quant_model)
            print(f'  Fused {len(fused_pairs)} Conv-BN pairs')

            # Reset seed so all bit-widths use identical butterfly rotation matrices.
            torch.manual_seed(args.seed)
            random.seed(args.seed)
            np.random.seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)

            layer_stats = quantize_model(quant_model, wbits, args.proj_extra,
                                         layers=args.layers, rescale=args.rescale,
                                         calibration_loader=calib_loader, device=args.device,
                                         use_gptq=args.gptq,
                                         use_rotation=not args.no_rot)
            all_layer_stats[str(wbits)] = layer_stats

        print(f'  Quantization time: {time.time() - t0:.1f}s')

        # Evaluate quantized model
        quant_logits, quant_acc = evaluate(
            quant_model, loader, args.device, desc=f'  {wbits}-bit')

        # Compute all metrics
        metrics = compute_metrics(fp32_logits, quant_logits, fp32_acc, quant_acc)
        print_metrics(metrics, wbits, method_label=method_label)
        all_results['bitwidth_results'][str(wbits)] = metrics

        del quant_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # -------------------------------------------------------------------------
    # [5] Summary table
    # -------------------------------------------------------------------------
    print(f'\n{"="*68}')
    print(f'SUMMARY TABLE  [{method_label}]')
    print(f'{"="*68}')
    header = f'{"Bits":<6} {"FP32 Acc":<12} {"Q Acc":<12} {"Drop":<10} ' \
             f'{"Top-1 Cons":<13} {"KL Div":<12} {"CosSim":<10}'
    print(header)
    print('-' * 68)
    for wbits_str, m in all_results['bitwidth_results'].items():
        print(
            f'{wbits_str:<6} '
            f'{m["fp32_accuracy"]:<12.2%} '
            f'{m["quant_accuracy"]:<12.2%} '
            f'{m["accuracy_drop"]:<10.2%} '
            f'{m["top1_consistency"]:<13.2%} '
            f'{m["kl_divergence"]:<12.6f} '
            f'{m["cosine_similarity"]:<10.6f}'
        )

    # -------------------------------------------------------------------------
    # [6] Save results
    # -------------------------------------------------------------------------
    mode_tag   = {'linear': 'linearonly', 'linear_pw': 'linearpw', 'all': 'alllayers'}[args.layers]
    ds_tag     = {'tiny_imagenet': 'tiny', 'imagenet_local': 'in1k', 'imagenet_hf': 'in1khf'}[args.dataset]
    if args.method == 'rtn':
        output_file = f'eval_results_{ds_tag}_rtn_{mode_tag}_n{args.nsamples}.json'
    else:
        rescale_tag = '_rescale' if args.rescale else ''
        calib_tag   = f'_calib{args.nsamples_calib}' if args.calib else '_datafree'
        gptq_tag    = '_gptq' if args.gptq else '_rtn'
        rot_tag     = '_norot' if args.no_rot else ''
        output_file = f'eval_results_{ds_tag}_quip_{mode_tag}{gptq_tag}{rot_tag}{calib_tag}{rescale_tag}_n{args.nsamples}.json'
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nResults saved to {output_file}')

    # Save per-layer quantization stats as companion file (used by plot_results.py)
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
