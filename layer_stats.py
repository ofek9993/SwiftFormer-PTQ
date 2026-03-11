"""
layer_stats.py — SwiftFormer-S Layer Quantization Coverage Report

Walks every weight-bearing layer in SwiftFormer-S and asks:
  "Would this layer be quantized, and via which path, under each --layers mode?"

The three modes we compare side-by-side:
  linear    — only nn.Linear (attention projections + classification heads)
  linear_pw — nn.Linear + 1x1 pointwise Conv2d (adds all the MLP layers)
  all       — everything: Linear + all Conv2d including depthwise and 3x3

For each layer the report shows:
  Params   — number of weight parameters (weight.numel())
  %Tot     — fraction of total model weight params
  linear   — quantization path under --layers linear   (- = skipped)
  lin_pw   — quantization path under --layers linear_pw
  all      — quantization path under --layers all
  Type     — Linear / PW-Conv (1x1) / DW-Conv (depthwise) / ConvNxN
  Shape    — weight tensor shape e.g. [out_C, in_C, kH, kW]
  Name     — full module path inside the model

Quantization paths:
  path_a — rotation (butterfly) + qfn_b (RMS scaling). Used for Linear and 1x1 PW-Conv.
           These layers have weight distributions that become approximately normal after
           rotation, so RMS scaling is optimal.
  path_b — no rotation + qfn_a (min-max per-channel). Used for DW-Conv and 3x3 Conv.
           These have too few parameters or irregular distributions where rotation
           does not help.
  -      — layer is skipped (kept in FP32) for this mode.

Output is printed to stdout AND saved to layer_stats_report.txt.
"""

import sys
import os
import torch
import torch.nn as nn
from io import StringIO

# Add workspace to path so we can import our QuIP PTQ utilities
sys.path.insert(0, '/workspace')
from transformers import AutoModelForImageClassification
from swiftformer_quip_ptq import classify_layer


# =============================================================================
# STEP 1 — Load the model
# =============================================================================
# We load SwiftFormer-S in FP32 eval mode. We do NOT need calibration data or
# GPU here — we only inspect weight shapes and parameter counts, no forward pass.

print("Loading SwiftFormer-S...")
model = AutoModelForImageClassification.from_pretrained('MBZUAI/swiftformer-s')
model.eval()


# =============================================================================
# STEP 2 — Walk all modules and collect per-layer statistics
# =============================================================================
# model.named_modules() yields (name, module) for every module in the tree,
# including nested ones (e.g. "swiftformer.encoder.network.6.blocks.5.attn.to_query").
#
# We only care about weight-bearing compute layers: nn.Linear and nn.Conv2d.
# Other modules (BatchNorm, LayerNorm, activations, etc.) hold no weight matrix
# worth quantizing in this study.
#
# For each layer we:
#   1. Count weight parameters.
#   2. Classify it under each --layers mode using classify_layer().
#   3. Determine the human-readable type (Linear / PW-Conv / DW-Conv / ConvNxN).

rows = []  # each row: (n_params, cl_lin, cl_linpw, cl_all, kind, shape, name)

for name, m in model.named_modules():

    # Skip anything that is not a weight-bearing compute layer
    if not isinstance(m, (nn.Linear, nn.Conv2d)):
        continue

    # Total number of scalar weights in this layer (e.g. [224, 896] -> 200704)
    n_params = m.weight.numel()

    # Ask classify_layer() whether this layer is quantized under each mode.
    # Returns 'path_a', 'path_b', or 'skip'.
    cl_lin   = classify_layer(name, m, layers='linear')
    cl_linpw = classify_layer(name, m, layers='linear_pw')
    cl_all   = classify_layer(name, m, layers='all')

    # Determine the human-readable layer type for the report
    if isinstance(m, nn.Linear):
        kind = 'Linear'
    elif m.groups == m.in_channels and m.groups > 1:
        # Depthwise conv: one filter per input channel (groups == in_channels)
        # These are tiny (e.g. [224, 1, 3, 3]) and have irregular distributions
        kind = 'DW-Conv'
    elif m.kernel_size == (1, 1):
        # Pointwise conv: 1x1 kernel — mathematically equivalent to nn.Linear
        # applied to each spatial position. These are the big MLP layers.
        kind = 'PW-Conv'
    else:
        # Regular spatial conv (3x3, etc.) — stem and embedding projections
        kind = 'Conv%dx%d' % (m.kernel_size[0], m.kernel_size[0])

    rows.append((n_params, cl_lin, cl_linpw, cl_all, kind, list(m.weight.shape), name))

# Sort by parameter count descending so the biggest layers appear first
rows.sort(key=lambda x: -x[0])

# Total weight parameters across all tracked layers
total_params = sum(r[0] for r in rows)


# =============================================================================
# STEP 3 — Build and print the report
# =============================================================================
# We write to both stdout and a StringIO buffer so we can save to file at the end.

def fmt_path(c):
    """Convert 'skip' to '-' for cleaner table output."""
    return '-' if c == 'skip' else c


output_lines = []

def out(line=''):
    """Print to stdout and buffer for file saving."""
    print(line)
    output_lines.append(line)


# --- Header ---
out()
out('SwiftFormer-S  —  Layer Quantization Coverage Report')
out('=' * 120)
out('%10s  %5s  %8s  %8s  %8s  %-8s  %-26s  %s' % (
    'Params', '%Tot', 'linear', 'lin_pw', 'all', 'Type', 'Shape', 'Name'))
out('-' * 120)

# --- One row per layer, sorted by param count ---
for n, cl_lin, cl_linpw, cl_all, kind, shape, name in rows:
    out('%10s  %5s  %8s  %8s  %8s  %-8s  %-26s  %s' % (
        '{:,}'.format(n),
        '%.1f%%' % (n / total_params * 100),
        fmt_path(cl_lin),
        fmt_path(cl_linpw),
        fmt_path(cl_all),
        kind,
        str(shape),
        name,
    ))

out()
out('Legend:')
out('  path_a = rotation (butterfly) + qfn_b (RMS scaling)  [Linear, 1x1 PW-Conv]')
out('  path_b = no rotation + qfn_a (min-max per-channel)    [DW-Conv, 3x3 Conv]')
out('  -      = skipped / kept in FP32 for this mode')


# =============================================================================
# STEP 4 — Summary footer: how many params get quantized per mode
# =============================================================================
# For each mode we sum params of all rows where the classification is not 'skip'.

out()
out('=' * 120)
out('SUMMARY — Parameters quantized per --layers mode')
out('-' * 50)

for mode, col_idx in [('linear', 1), ('linear_pw', 2), ('all', 3)]:
    quant_params = sum(r[0] for r in rows if r[col_idx] != 'skip')
    fp32_params  = total_params - quant_params
    out('  --layers %-12s  quantized: %9s  (%5.1f%%)   fp32: %9s  (%5.1f%%)' % (
        mode,
        '{:,}'.format(quant_params), quant_params / total_params * 100,
        '{:,}'.format(fp32_params),  fp32_params  / total_params * 100,
    ))

out()
out('  Total weight params: {:,}'.format(total_params))
out('=' * 120)


# =============================================================================
# STEP 5 — Save report to file
# =============================================================================

output_file = os.path.join('/workspace', 'layer_stats_report.txt')
with open(output_file, 'w') as f:
    f.write('\n'.join(output_lines) + '\n')

print()
print('Report saved to: %s' % output_file)
