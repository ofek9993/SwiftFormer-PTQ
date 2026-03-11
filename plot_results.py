#!/usr/bin/env python3
"""
plot_results.py — Visualize SwiftFormer quantization experiment results.

Generates two figures from JSON result files produced by swiftformer_eval_pipeline.py:

  Figure 1 — Main metrics (saved as <output>_metrics.pdf):
    • Top-1 Accuracy vs bit-width (grouped bar chart)
    • Accuracy Drop vs FP32 (line chart)
    • KL Divergence vs bit-width (lower = less distribution shift)
    • Cosine Similarity to FP32 logits (higher = more faithful)

  Figure 2 — Per-layer analysis (saved as <output>_layers.pdf):
    • Hessian-weighted quantization error per layer (bar chart)
    • Column-norm std reduction by rotation (scatter — shows rotation effectiveness)
    Only generated when *_layers.json companion files exist.

Usage:
    python3 plot_results.py *.json
    python3 plot_results.py file1.json file2.json --output ablation
    python3 plot_results.py *.json --output results/my_run --dpi 200
"""

import sys
import os
import json
import argparse
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec
except ImportError:
    print("ERROR: matplotlib not installed.  Run:  pip install matplotlib")
    sys.exit(1)


# =============================================================================
# Color palette — one color per method, consistent across all figures
# =============================================================================

METHOD_COLORS = {
    'RTN':                  '#e74c3c',   # red    — worst expected
    'QuIP RTN (rot only)':  '#3498db',   # blue   — rotation helps
    'GPTQ (no rot)':        '#f39c12',   # orange — GPTQ helps
    'GPTQ + Rotation':      '#2ecc71',   # green  — best expected
}

FP32_COLOR  = '#2c3e50'
GRID_ALPHA  = 0.25
SPINE_ALPHA = 0.4


def _label_from_path(path: str) -> str:
    """Derive a readable method label from the JSON filename."""
    name = Path(path).stem
    if '_rtn_' in name and 'quip' not in name:
        return 'RTN'
    if 'quip' in name:
        if '_gptq_norot' in name:
            return 'GPTQ (no rot)'
        if '_gptq' in name:
            return 'GPTQ + Rotation'
        if '_rtn' in name:
            return 'QuIP RTN (rot only)'
    return name  # fallback


def _color(label: str) -> str:
    return METHOD_COLORS.get(label, '#95a5a6')


def load_all(paths):
    """Load result JSON files + companion layer stats if present."""
    records = []
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        label = _label_from_path(p)

        layers_path = p.replace('.json', '_layers.json')
        layer_stats = None
        if os.path.exists(layers_path):
            with open(layers_path) as f:
                layer_stats = json.load(f)
            print(f"  {label}: loaded + layer stats ({layers_path})")
        else:
            print(f"  {label}: loaded (no companion _layers.json found)")

        records.append({
            'label':       label,
            'data':        data,
            'layer_stats': layer_stats,
        })
    return records


# =============================================================================
# Figure 1 — Main accuracy & metric comparison
# =============================================================================

def fig_metrics(records):
    """
    2×2 grid:
      [0,0] Accuracy vs bits  (grouped bar chart)
      [0,1] Accuracy drop     (line chart)
      [1,0] KL divergence     (line chart, lower=better)
      [1,1] Cosine similarity (line chart, higher=better)
    """
    # Collect bit-widths present across all files
    all_bits = set()
    for r in records:
        all_bits.update(r['data'].get('bitwidth_results', {}).keys())
    bits = sorted([int(b) for b in all_bits], reverse=True)   # e.g. [4, 3, 2]

    fp32_acc = records[0]['data'].get('fp32_accuracy', None)
    model    = records[0]['data'].get('model', 'SwiftFormer-S')
    layers   = records[0]['data'].get('layers', '?')

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        f'SwiftFormer-S Quantization Ablation\n'
        f'Model: {model}  |  Layers quantized: {layers}  |  '
        f'FP32 accuracy: {fp32_acc*100:.2f}%' if fp32_acc else
        f'SwiftFormer-S Quantization Ablation  |  Layers: {layers}',
        fontsize=13, fontweight='bold', y=1.01,
    )

    ax_acc, ax_drop, ax_kl, ax_cos = axes.flatten()
    x        = np.arange(len(bits))
    n_m      = len(records)
    bw       = 0.7 / n_m
    offsets  = np.linspace(-(n_m - 1) / 2, (n_m - 1) / 2, n_m) * bw

    # ── Panel 1: Top-1 Accuracy (grouped bars) ────────────────────────────────
    for idx, r in enumerate(records):
        accs = [r['data']['bitwidth_results'].get(str(b), {}).get('quant_accuracy') for b in bits]
        xi = x + offsets[idx]
        yi = [a * 100 if a is not None else 0 for a in accs]
        bars = ax_acc.bar(xi, yi, width=bw, color=_color(r['label']),
                          label=r['label'], alpha=0.88, edgecolor='white', linewidth=0.6)
        for bar, v in zip(bars, yi):
            if v > 0:
                ax_acc.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 0.15,
                            f'{v:.1f}', ha='center', va='bottom',
                            fontsize=7.5, fontweight='bold')

    if fp32_acc:
        ax_acc.axhline(fp32_acc * 100, color=FP32_COLOR, linewidth=2,
                       linestyle='--', label=f'FP32 = {fp32_acc*100:.2f}%', zorder=5)

    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels([f'{b}-bit' for b in bits], fontsize=11)
    ax_acc.set_ylabel('Top-1 Accuracy (%)', fontsize=11)
    ax_acc.set_title('Top-1 Accuracy vs Bit-width', fontweight='bold')
    ax_acc.legend(fontsize=8.5, loc='lower left', framealpha=0.85)
    ymin = (fp32_acc * 100 - 15) if fp32_acc else 50
    ax_acc.set_ylim(max(0, ymin), (fp32_acc * 100 + 3) if fp32_acc else 100)
    ax_acc.grid(axis='y', alpha=GRID_ALPHA)
    for spine in ax_acc.spines.values():
        spine.set_alpha(SPINE_ALPHA)

    # ── Panel 2: Accuracy Drop (lines) ───────────────────────────────────────
    for r in records:
        drops = [r['data']['bitwidth_results'].get(str(b), {}).get('accuracy_drop') for b in bits]
        vbits = [bits[i] for i, d in enumerate(drops) if d is not None]
        vdrop = [d * 100 for d in drops if d is not None]
        if not vdrop:
            continue
        ax_drop.plot(vbits, vdrop, 'o-', color=_color(r['label']),
                     label=r['label'], linewidth=2.2, markersize=8)
        for bx, dy in zip(vbits, vdrop):
            ax_drop.annotate(f'{dy:.2f}%', (bx, dy),
                             textcoords='offset points', xytext=(6, 4), fontsize=8)

    ax_drop.axhline(0, color='gray', linewidth=1, linestyle='-', alpha=0.5)
    ax_drop.set_xlabel('Bit-width', fontsize=11)
    ax_drop.set_ylabel('Accuracy Drop (%)', fontsize=11)
    ax_drop.set_title('Accuracy Drop vs FP32\n(lower is better)', fontweight='bold')
    ax_drop.set_xticks(bits)
    ax_drop.invert_xaxis()
    ax_drop.legend(fontsize=8.5, framealpha=0.85)
    ax_drop.grid(alpha=GRID_ALPHA)
    for spine in ax_drop.spines.values():
        spine.set_alpha(SPINE_ALPHA)

    # ── Panel 3: KL Divergence (lines) ───────────────────────────────────────
    for r in records:
        kls = [r['data']['bitwidth_results'].get(str(b), {}).get('kl_divergence') for b in bits]
        vbits = [bits[i] for i, k in enumerate(kls) if k is not None]
        vkls  = [k for k in kls if k is not None]
        if not vkls:
            continue
        ax_kl.plot(vbits, vkls, 's--', color=_color(r['label']),
                   label=r['label'], linewidth=2.2, markersize=8)

    ax_kl.axhline(0, color='gray', linewidth=1, alpha=0.5)
    ax_kl.set_xlabel('Bit-width', fontsize=11)
    ax_kl.set_ylabel('KL Divergence  KL(quant ∥ FP32)', fontsize=10)
    ax_kl.set_title('Output Distribution Shift\n(KL Divergence — lower is better)', fontweight='bold')
    ax_kl.set_xticks(bits)
    ax_kl.invert_xaxis()
    ax_kl.legend(fontsize=8.5, framealpha=0.85)
    ax_kl.grid(alpha=GRID_ALPHA)
    for spine in ax_kl.spines.values():
        spine.set_alpha(SPINE_ALPHA)

    # ── Panel 4: Cosine Similarity (lines) ───────────────────────────────────
    for r in records:
        coss = [r['data']['bitwidth_results'].get(str(b), {}).get('cosine_similarity') for b in bits]
        vbits = [bits[i] for i, c in enumerate(coss) if c is not None]
        vcoss = [c for c in coss if c is not None]
        if not vcoss:
            continue
        ax_cos.plot(vbits, vcoss, '^-', color=_color(r['label']),
                    label=r['label'], linewidth=2.2, markersize=8)

    ax_cos.axhline(1.0, color=FP32_COLOR, linewidth=1.5, linestyle='--',
                   alpha=0.7, label='FP32 = 1.0 (ideal)')
    ax_cos.set_xlabel('Bit-width', fontsize=11)
    ax_cos.set_ylabel('Cosine Similarity', fontsize=11)
    ax_cos.set_title('Logit Vector Similarity to FP32\n(higher is better)', fontweight='bold')
    ax_cos.set_xticks(bits)
    ax_cos.invert_xaxis()
    ax_cos.legend(fontsize=8.5, framealpha=0.85)
    ax_cos.grid(alpha=GRID_ALPHA)
    for spine in ax_cos.spines.values():
        spine.set_alpha(SPINE_ALPHA)

    plt.tight_layout()
    return fig


# =============================================================================
# Figure 2 — Per-layer analysis (needs _layers.json companion files)
# =============================================================================

def fig_layers(records):
    """
    For each bit-width:
      Top row    — Hessian-weighted quantization error per layer
      Bottom row — Column-norm std reduction factor per layer
                   (how much rotation compressed the weight distribution)
    """
    has_stats = any(r['layer_stats'] is not None for r in records)
    if not has_stats:
        return None

    all_bits = set()
    for r in records:
        if r['layer_stats']:
            all_bits.update(r['layer_stats'].keys())
    bits = sorted([int(b) for b in all_bits], reverse=True)
    n_bits = len(bits)

    fig, axes = plt.subplots(2, n_bits, figsize=(max(7 * n_bits, 14), 11),
                              squeeze=False)
    fig.suptitle('Per-Layer Quantization Analysis', fontsize=13, fontweight='bold')

    for col, wbits in enumerate(bits):
        ws = str(wbits)

        # ── Top: Hessian error per layer ─────────────────────────────────────
        ax_err = axes[0, col]
        n_methods_with_stats = sum(1 for r in records
                                   if r['layer_stats'] and ws in r['layer_stats'])
        bar_w = 0.8 / max(n_methods_with_stats, 1)
        m_idx = 0

        for r in records:
            if r['layer_stats'] is None or ws not in r['layer_stats']:
                continue
            ld     = r['layer_stats'][ws]
            names  = list(ld.keys())
            errors = [v.get('error', 0) for v in ld.values()]
            x      = np.arange(len(errors))
            offset = (m_idx - (n_methods_with_stats - 1) / 2) * bar_w
            ax_err.bar(x + offset, errors, width=bar_w,
                       color=_color(r['label']), label=r['label'],
                       alpha=0.8, edgecolor='white', linewidth=0.4)
            m_idx += 1

        ax_err.set_title(f'{wbits}-bit  Hessian Error per Layer\n'
                         f'(trace[(W_q−W)·H·(W_q−W)ᵀ]  lower = better)',
                         fontweight='bold', fontsize=9)
        ax_err.set_ylabel('Hessian Error', fontsize=9)
        ax_err.set_xlabel('Layer index', fontsize=9)
        ax_err.legend(fontsize=7.5, framealpha=0.85)
        ax_err.grid(axis='y', alpha=GRID_ALPHA)
        ax_err.tick_params(axis='x', labelsize=7)
        for spine in ax_err.spines.values():
            spine.set_alpha(SPINE_ALPHA)

        # ── Bottom: Column-norm std reduction (rotation effectiveness) ───────
        ax_rot = axes[1, col]

        for r in records:
            if r['layer_stats'] is None or ws not in r['layer_stats']:
                continue
            ld          = r['layer_stats'][ws]
            reductions  = [v.get('col_norm_std_reduction', 1.0) for v in ld.values()]
            strategies  = [v.get('strategy', '') for v in ld.values()]
            x           = np.arange(len(reductions))

            # Only path_a layers have meaningful reductions (path_b never rotates)
            path_a_mask = [s == 'path_a' for s in strategies]
            x_a    = [xi for xi, m in zip(x, path_a_mask) if m]
            red_a  = [red for red, m in zip(reductions, path_a_mask) if m]

            if x_a:
                ax_rot.plot(x_a, red_a, 'o-', color=_color(r['label']),
                            label=r['label'], linewidth=1.8, markersize=5, alpha=0.85)

        ax_rot.axhline(1.0, color='gray', linewidth=1.2, linestyle='--',
                       alpha=0.6, label='1.0 = no reduction (no rotation)')
        ax_rot.set_title(f'{wbits}-bit  Rotation Effectiveness\n'
                         f'(col-norm std before / after rotation — higher = more uniform)',
                         fontweight='bold', fontsize=9)
        ax_rot.set_ylabel('Std reduction factor  (↑ = more uniform)', fontsize=9)
        ax_rot.set_xlabel('Layer index (path_a layers only)', fontsize=9)
        ax_rot.legend(fontsize=7.5, framealpha=0.85)
        ax_rot.grid(alpha=GRID_ALPHA)
        ax_rot.tick_params(axis='x', labelsize=7)
        for spine in ax_rot.spines.values():
            spine.set_alpha(SPINE_ALPHA)

    plt.tight_layout()
    return fig


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Plot SwiftFormer quantization ablation results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('files', nargs='+', help='JSON result files to plot')
    parser.add_argument('--output', default='quant_ablation',
                        help='Output filename base (default: quant_ablation). '
                             'Produces <base>_metrics.pdf and <base>_layers.pdf.')
    parser.add_argument('--dpi', type=int, default=150,
                        help='DPI for raster formats (default: 150)')
    args = parser.parse_args()

    print(f"\nLoading {len(args.files)} result file(s)...")
    records = load_all(args.files)
    print()

    # ── Figure 1: Main metrics ────────────────────────────────────────────────
    print("Generating Figure 1: Main metrics...")
    f1 = fig_metrics(records)
    out1 = args.output + '_metrics.pdf'
    f1.savefig(out1, dpi=args.dpi, bbox_inches='tight')
    print(f"  → Saved: {out1}")
    plt.close(f1)

    # ── Figure 2: Per-layer analysis ──────────────────────────────────────────
    print("Generating Figure 2: Per-layer analysis...")
    f2 = fig_layers(records)
    if f2 is not None:
        out2 = args.output + '_layers.pdf'
        f2.savefig(out2, dpi=args.dpi, bbox_inches='tight')
        print(f"  → Saved: {out2}")
        plt.close(f2)
    else:
        print("  → Skipped (no *_layers.json companion files found alongside the JSONs)")
        print("     Run QuIP experiments first — the eval pipeline saves them automatically.")

    print(f"\nDone.\n")


if __name__ == '__main__':
    main()
