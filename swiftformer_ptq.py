#!/usr/bin/env python3
"""
SwiftFormer Post-Training Quantization Pipeline

Applies QuIP rotation-based PTQ to SwiftFormer-S and evaluates accuracy on
ImageNet-1k (HuggingFace streaming).

Usage:
    # GPTQ + Rotation, linear + PW-Conv layers:
    python3 swiftformer_ptq.py --method quip --wbits 4 3 --layers linear_pw \
        --hf_token $HF_TOKEN --nsamples 49872 --calib --gptq --rescale

    # RTN baseline:
    python3 swiftformer_ptq.py --method rtn --wbits 4 3 --layers linear_pw \
        --hf_token $HF_TOKEN --nsamples 49872
"""

import os
import argparse
import copy
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoModelForImageClassification
from datasets import load_dataset

from quip import QuantMethod, Quantizer, Nearest, GPTQ

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# =============================================================================
# Dataset — HuggingFace ImageNet-1k streaming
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


class HFImageNetVal(Dataset):
    """Wraps pre-fetched HuggingFace imagenet-1k items. Labels are ILSVRC integers (0-999)."""
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img   = self.items[idx]['image'].convert('RGB')
        label = self.items[idx]['label']
        return self.transform(img), label


def build_dataloaders(args):
    """
    Stream imagenet-1k from HuggingFace. Returns (calib_loader_or_None, eval_loader).

    Requirements:
      1. Accept dataset terms at https://huggingface.co/datasets/ILSVRC/imagenet-1k
      2. Provide a token via --hf_token or $HF_TOKEN env var.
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
    for item in tqdm(ds_stream.take(n_total), total=n_total, desc='  Streaming', ncols=80):
        items.append({'image': item['image'], 'label': item['label']})

    transform = _imagenet_transform()

    calib_loader = None
    if args.calib:
        calib_loader = DataLoader(
            HFImageNetVal(items[:n_calib], transform),
            batch_size=args.batch_size, shuffle=False,
            num_workers=0, pin_memory=False,
        )
        print(f'  Calibration : {n_calib} images')

    eval_loader = DataLoader(
        HFImageNetVal(items[n_calib:], transform),
        batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=False,
    )
    print(f'  Evaluation  : {args.nsamples} images')
    return calib_loader, eval_loader


# =============================================================================
# Layer Classification
# =============================================================================

def classify_layer(name, module, layers='linear'):
    """
    Decide whether a layer should be quantized (with rotation) or skipped.

    layers modes:
      'linear'    – only nn.Linear (attention projections + head, ~13% params)
      'linear_pw' – nn.Linear + 1×1 PW-Conv (~92% params)

    Returns True (quantize) or False (skip).
    """
    if isinstance(module, nn.Linear):
        return True

    if isinstance(module, nn.Conv2d) and layers == 'linear_pw':
        is_depthwise = (module.groups == module.in_channels and module.groups > 1)
        is_pointwise = (module.kernel_size == (1, 1) and not is_depthwise)
        return is_pointwise

    return False


def find_quantizable_layers(model, layers='linear'):
    """Return list of (name, module) tuples for all quantizable layers."""
    return [
        (name, module)
        for name, module in model.named_modules()
        if classify_layer(name, module, layers=layers)
    ]


# =============================================================================
# Hessian Collection
# =============================================================================

def collect_hessians(model, calibration_loader, layers, device):
    """
    Compute per-layer Hessian H = (1/N) Σ xᵢxᵢᵀ via forward hooks.

    Registers a hook on each quantizable layer that accumulates H from the
    input activations. Runs calibration_loader through the model, then removes
    all hooks. Returns dict {layer_name: Nearest instance with populated .H}.
    """
    model.eval()
    model.to(device)

    quant_methods = {}
    for name, module in layers:
        qm = Nearest(module)
        qm.quantizer = Quantizer()
        quant_methods[name] = qm

    handles = []
    def make_hook(qm):
        def hook(module, inp, out):
            qm.add_batch(inp[0].data, out.data)
        return hook

    for name, module in layers:
        handles.append(module.register_forward_hook(make_hook(quant_methods[name])))

    n_images = 0
    with torch.no_grad():
        for images, _ in calibration_loader:
            images = images.to(device)
            model(images)
            n_images += images.shape[0]

    for h in handles:
        h.remove()

    

    for name, qm in quant_methods.items():
        qm.post_batch()

    return quant_methods


# =============================================================================
# Quantization
# =============================================================================

def _quantize_one_layer(qm, wbits, use_rotation=True,
                        rescale=False, use_real_hessian=False, use_gptq=False):
    """
    Run preproc → quantize → postproc for a single layer.

    Pipeline:
      1. [rescale]   diagonal pre-conditioning using Hessian diagonal
      2. [rotation]  W_rot = U @ W @ Vᵀ  — spreads weight energy uniformly
      3. [GPTQ/RTN]  quantize weights
      4. [postproc]  un-rotate back to original weight space
    """
    apply_rescale = rescale and isinstance(qm.layer, nn.Linear)
    qfn = 'b' if use_rotation else 'a'
    qm.quantizer.configure(bits=wbits, perchannel=True, qfn=qfn)
    qm.preproc(
        preproc_gptqH=use_real_hessian or use_gptq,
        percdamp=0.01,
        preproc_rescale=apply_rescale,
        preproc_proj=use_rotation,
        preproc_proj_extra=0,
    )
    qm.fasterquant()

    return {'error': qm.error, 'time': qm.time}


def quantize_model(model, wbits, layers='linear', rescale=False,
                   calibration_loader=None, device='cpu',
                   use_gptq=False, use_rotation=True):
    """
    Quantize all eligible layers of the model in-place.

    Args:
        layers:             'linear' | 'linear_pw'
        rescale:            Diagonal weight-magnitude pre-conditioning.
        calibration_loader: If given, compute Hessian H from calibration images.
                            If None, use H=Identity (data-free mode).
        use_gptq:           Sequential column-wise error compensation.
        use_rotation:       Apply butterfly rotation (set False to ablate).
    """
    quantizable = find_quantizable_layers(model, layers=layers)
    use_real_hessian = calibration_loader is not None

    algo = ('GPTQ' if use_gptq else 'RTN') + ('+Rot' if use_rotation else '') + ('+Rescale' if rescale else '')
    print(f"\n  {len(quantizable)} layers  [{algo}  {'calib' if use_real_hessian else 'data-free'}]")

    if use_real_hessian:
        quant_methods = collect_hessians(model, calibration_loader, quantizable, device)

    for name, module in tqdm(quantizable, desc='  Quantizing', ncols=80):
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

        _quantize_one_layer(
            qm, wbits,
            use_rotation=use_rotation,
            rescale=rescale,
            use_real_hessian=use_real_hessian,
            use_gptq=use_gptq,
        )
        qm.free()


# =============================================================================
# RTN Baseline
# =============================================================================

def quantize_model_rtn(model, wbits, layers='linear'):
    """
    Round-To-Nearest baseline. No rotation, no Hessian, no calibration data.
    Per-channel symmetric min-max (qfn='a') applied directly to weights.
    """
    quantizable = find_quantizable_layers(model, layers=layers)
    for name, module in tqdm(quantizable, desc=f'  RTN {wbits}-bit', ncols=80):
        W = module.weight.data.clone()
        q = Quantizer()
        q.configure(bits=wbits, perchannel=True, sym=True, qfn='a')
        q.find_params(W, weight=True)
        module.weight.data = q.quantize(W).to(W.dtype)


# =============================================================================
# Evaluation & Metrics
# =============================================================================

@torch.no_grad()
def evaluate(model, loader, device, desc="Evaluating"):
    """Run inference, return (all_logits [N,1000], top1_accuracy)."""
    model.eval()
    model.to(device)

    all_logits = []
    correct    = 0
    total      = 0

    for images, labels in tqdm(loader, desc=desc, ncols=80):
        images = images.to(device)
        logits = model(images).logits.cpu()
        all_logits.append(logits)

        preds    = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return torch.cat(all_logits, dim=0), correct / total if total > 0 else 0.0


def compute_metrics(fp32_logits, quant_logits, fp32_acc, quant_acc):
    """Compare FP32 and quantized logit tensors [N, 1000]. Returns metrics dict."""
    diff = fp32_logits - quant_logits

    cos_sim  = F.cosine_similarity(fp32_logits, quant_logits, dim=-1).mean().item()
    kl_div   = F.kl_div(
        F.log_softmax(fp32_logits.float(), dim=-1),
        F.softmax(quant_logits.float(), dim=-1),
        reduction='batchmean',
    ).item()

    fp32_preds  = fp32_logits.argmax(dim=-1)
    quant_preds = quant_logits.argmax(dim=-1)
    top5_hits   = (quant_logits.topk(5, dim=-1).indices == fp32_preds.unsqueeze(1)).any(dim=1)

    return {
        'fp32_accuracy':     fp32_acc,
        'quant_accuracy':    quant_acc,
        'accuracy_drop':     fp32_acc - quant_acc,
        'logit_mae':         diff.abs().mean().item(),
        'logit_max_diff':    diff.abs().max().item(),
        'cosine_similarity': cos_sim,
        'kl_divergence':     kl_div,
        'top1_consistency':  (fp32_preds == quant_preds).float().mean().item(),
        'top5_consistency':  top5_hits.float().mean().item(),
    }


def print_metrics(metrics, wbits, method_label='QuIP'):
    print(f"\n{'='*60}")
    print(f"  RESULTS: {wbits}-bit {method_label}")
    print(f"{'='*60}")
    print(f"  Top-1 Accuracy    : FP32 {metrics['fp32_accuracy']:.2%}  →  "
          f"Quantized {metrics['quant_accuracy']:.2%}  "
          f"(drop: {metrics['accuracy_drop']:.2%})")
    print(f"  Cosine Similarity : {metrics['cosine_similarity']:.6f}")
    print(f"  KL Divergence     : {metrics['kl_divergence']:.6f}")
    print(f"  Top-1 Consistency : {metrics['top1_consistency']:.2%}")
    print(f"  Top-5 Consistency : {metrics['top5_consistency']:.2%}")
    print(f"  Logit MAE         : {metrics['logit_mae']:.6f}")


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='SwiftFormer Post-Training Quantization Pipeline',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    # quantization
    parser.add_argument('--method', type=str, default='quip', choices=['quip', 'rtn'],
                        help='quip: rotation + Hessian pipeline  |  rtn: naive baseline')
    parser.add_argument('--wbits', type=int, nargs='+', default=[4, 3],
                        help='Bit widths to evaluate, e.g. --wbits 4 3 2  (default: 4 3)')
    parser.add_argument('--layers', type=str, default='linear',
                        choices=['linear', 'linear_pw'],
                        help='linear: nn.Linear only (~13%% params)\n'
                             'linear_pw: nn.Linear + 1×1 PW-Conv (~92%% params)')
    parser.add_argument('--gptq', action='store_true',
                        help='Use GPTQ sequential column compensation instead of RTN.')
    parser.add_argument('--no_rot', action='store_true',
                        help='Disable butterfly rotation (ablation: GPTQ without rotation).')
    parser.add_argument('--rescale', action='store_true',
                        help='Diagonal weight-magnitude rescaling before rotation.')
    parser.add_argument('--calib', action='store_true',
                        help='Compute Hessian from calibration images (128 by default).\n'
                             'Without this flag H=Identity (data-free mode).')
    parser.add_argument('--nsamples_calib', type=int, default=128,
                        help='Number of calibration images (default: 128).')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed — ensures identical rotations across bit-widths.')
    # dataset
    parser.add_argument('--hf_token', type=str, default='',
                        help='HuggingFace token for imagenet-1k access.')
    parser.add_argument('--nsamples', type=int, default=200,
                        help='Number of evaluation images (default: 200).')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output_dir', type=str, default='',
                        help='Directory to write result JSON files.')

    args = parser.parse_args()

    # RTN never needs calibration data
    if args.method == 'rtn' and args.calib:
        args.calib = False

    print('=' * 60)
    print('SwiftFormer Post-Training Quantization')
    print('=' * 60)
    print(f'  Method   : {args.method.upper()}')
    print(f'  Bits     : {args.wbits}')
    print(f'  Layers   : {args.layers}')
    print(f'  Samples  : {args.nsamples}')
    print(f'  Device   : {args.device}')
    if args.method == 'quip':
        print(f'  GPTQ     : {args.gptq}')
        print(f'  Rotation : {not args.no_rot}')
        print(f'  Rescale  : {args.rescale}')
        print(f'  Calib    : {args.calib} (n={args.nsamples_calib})')
        print(f'  Seed     : {args.seed}')

    # -------------------------------------------------------------------------
    # [1] Load model
    # -------------------------------------------------------------------------
    print('\n[1] Loading SwiftFormer-S from HuggingFace...')
    model = AutoModelForImageClassification.from_pretrained('MBZUAI/swiftformer-s')
    model.eval()
    print(f'  Parameters: {sum(p.numel() for p in model.parameters()):,}')

    # -------------------------------------------------------------------------
    # [2] Build dataset
    # -------------------------------------------------------------------------
    calib_loader, eval_loader = build_dataloaders(args)

    # -------------------------------------------------------------------------
    # [3] FP32 baseline
    # -------------------------------------------------------------------------
    print('\n[3] FP32 baseline...')
    fp32_logits, fp32_acc = evaluate(copy.deepcopy(model), eval_loader, args.device, desc='  FP32')
    print(f'  FP32 Top-1: {fp32_acc:.2%}')

    # -------------------------------------------------------------------------
    # [4] Quantize + evaluate at each bit-width
    # -------------------------------------------------------------------------
    all_results = {
        'model':            'MBZUAI/swiftformer-s',
        'method':           args.method,
        'nsamples':         args.nsamples,
        'layers':           args.layers,
        'fp32_accuracy':    fp32_acc,
        'bitwidth_results': {},
    }
    if args.method == 'quip':
        all_results.update({
            'gptq':           args.gptq,
            'rescale':        args.rescale,
            'calib':          args.calib,
            'seed':           args.seed,
            'nsamples_calib': args.nsamples_calib if args.calib else 0,
        })

    method_label = args.method.upper()

    for wbits in args.wbits:
        print(f'\n[4] Quantizing to {wbits}-bit  [{method_label}, {args.layers}]...')

        quant_model = copy.deepcopy(model)
        quant_model.eval()

        t0 = time.time()
        if args.method == 'rtn':
            quantize_model_rtn(quant_model, wbits, layers=args.layers)
        else:
            torch.manual_seed(args.seed)
            random.seed(args.seed)
            np.random.seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)

            quantize_model(
                quant_model, wbits,
                layers=args.layers,
                rescale=args.rescale,
                calibration_loader=calib_loader,
                device=args.device,
                use_gptq=args.gptq,
                use_rotation=not args.no_rot,
            )

        print(f'  Quantization time: {time.time() - t0:.1f}s')

        quant_logits, quant_acc = evaluate(
            quant_model, eval_loader, args.device, desc=f'  {wbits}-bit')

        metrics = compute_metrics(fp32_logits, quant_logits, fp32_acc, quant_acc)
        print_metrics(metrics, wbits, method_label=method_label)
        all_results['bitwidth_results'][str(wbits)] = metrics

        del quant_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # [5] Summary table
    # -------------------------------------------------------------------------
    print(f'\n{"="*60}')
    print(f'SUMMARY  [{method_label}]')
    print(f'{"="*60}')
    print(f'{"Bits":<6} {"FP32 Acc":<12} {"Q Acc":<12} {"Drop":<10} {"CosSim":<10} {"KL Div"}')
    print('-' * 60)
    for wbits_str, m in all_results['bitwidth_results'].items():
        print(f'{wbits_str:<6} '
              f'{m["fp32_accuracy"]:<12.2%} '
              f'{m["quant_accuracy"]:<12.2%} '
              f'{m["accuracy_drop"]:<10.2%} '
              f'{m["cosine_similarity"]:<10.6f} '
              f'{m["kl_divergence"]:.6f}')

    # -------------------------------------------------------------------------
    # [6] Save results
    # -------------------------------------------------------------------------
    mode_tag = {'linear': 'linearonly', 'linear_pw': 'linearpw'}[args.layers]

    if args.method == 'rtn':
        fname = f'eval_results_in1khf_rtn_{mode_tag}_n{args.nsamples}.json'
    else:
        rescale_tag = '_rescale' if args.rescale else ''
        calib_tag   = f'_calib{args.nsamples_calib}' if args.calib else '_datafree'
        gptq_tag    = '_gptq' if args.gptq else '_rtn'
        rot_tag     = '_norot' if args.no_rot else ''
        fname = (f'eval_results_in1khf_quip_{mode_tag}'
                 f'{gptq_tag}{rot_tag}{calib_tag}{rescale_tag}'
                 f'_n{args.nsamples}.json')

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = os.path.join(args.output_dir, fname)
    else:
        output_file = fname

    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f'\nResults saved to {output_file}')


if __name__ == '__main__':
    main()
