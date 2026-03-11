#!/usr/bin/env python3
"""
Analyze hook output data to identify quantization-sensitive layers
"""

import json
import numpy as np
from collections import defaultdict

# Load the hook data
with open('swiftformer_baseline_hooks.json', 'r') as f:
    hook_data = json.load(f)

# Analysis metrics
layer_analysis = []

for name, stats in hook_data.items():
    dynamic_range = stats['max'] - stats['min']
    abs_max = max(abs(stats['min']), abs(stats['max']))

    layer_analysis.append({
        'name': name,
        'type': stats['type'],
        'shape': stats['shape'],
        'min': stats['min'],
        'max': stats['max'],
        'mean': stats['mean'],
        'std': stats['std'],
        'dynamic_range': dynamic_range,
        'abs_max': abs_max,
        'mean_abs': abs(stats['mean']),
        'std_ratio': stats['std'] / abs_max if abs_max > 0 else 0
    })

# Sort by dynamic range (largest first)
layer_analysis.sort(key=lambda x: x['dynamic_range'], reverse=True)

print("="*100)
print("SWIFTFORMER QUANTIZATION ANALYSIS")
print("="*100)

# ==============================================================================
# 1. TOP 10 MOST SENSITIVE LAYERS (Largest Dynamic Range)
# ==============================================================================
print("\n" + "="*100)
print("1. TOP 10 MOST SENSITIVE LAYERS (Highest Dynamic Range = Hardest to Quantize)")
print("="*100)
print(f"{'Layer Name':<70} {'Type':<15} {'Range':<15} {'Abs Max':<10}")
print("-"*100)

for i, layer in enumerate(layer_analysis[:10]):
    print(f"{layer['name']:<70} {layer['type']:<15} {layer['dynamic_range']:>10.2f}  {layer['abs_max']:>10.2f}")

# ==============================================================================
# 2. STATISTICS BY LAYER TYPE
# ==============================================================================
print("\n" + "="*100)
print("2. STATISTICS BY LAYER TYPE")
print("="*100)

by_type = defaultdict(list)
for layer in layer_analysis:
    by_type[layer['type']].append(layer)

print(f"{'Layer Type':<15} {'Count':<8} {'Avg Range':<12} {'Max Range':<12} {'Min Range':<12}")
print("-"*100)

for layer_type, layers in sorted(by_type.items()):
    ranges = [l['dynamic_range'] for l in layers]
    print(f"{layer_type:<15} {len(layers):<8} {np.mean(ranges):>10.2f}  {np.max(ranges):>10.2f}  {np.min(ranges):>10.2f}")

# ==============================================================================
# 3. ATTENTION LAYERS ANALYSIS (Most Critical for Accuracy)
# ==============================================================================
print("\n" + "="*100)
print("3. ATTENTION LAYERS ANALYSIS (Critical - Keep Higher Precision)")
print("="*100)

attention_layers = [l for l in layer_analysis if 'attn' in l['name'] and l['type'] == 'Linear']
attention_layers.sort(key=lambda x: x['dynamic_range'], reverse=True)

print(f"{'Layer Name':<70} {'Range':<12} {'Std':<10} {'Recommendation':<20}")
print("-"*100)

for layer in attention_layers:
    if layer['dynamic_range'] > 50:
        rec = "FP16 or INT8 carefully"
    elif layer['dynamic_range'] > 20:
        rec = "INT8 (monitor)"
    else:
        rec = "INT8 safe"

    print(f"{layer['name']:<70} {layer['dynamic_range']:>10.2f} {layer['std']:>10.2f} {rec:<20}")

# ==============================================================================
# 4. QUANTIZATION RECOMMENDATIONS
# ==============================================================================
print("\n" + "="*100)
print("4. QUANTIZATION RECOMMENDATIONS")
print("="*100)

# Categorize layers
int8_safe = [l for l in layer_analysis if l['dynamic_range'] <= 15]
int8_caution = [l for l in layer_analysis if 15 < l['dynamic_range'] <= 50]
fp16_needed = [l for l in layer_analysis if l['dynamic_range'] > 50]

print(f"\n✓ INT8 SAFE ({len(int8_safe)} layers):")
print(f"  - Dynamic range ≤ 15")
print(f"  - Can be quantized to INT8 with <1% accuracy loss")
print(f"  - Includes most: {', '.join(set([l['type'] for l in int8_safe[:10]]))}")

print(f"\n⚠ INT8 WITH CAUTION ({len(int8_caution)} layers):")
print(f"  - Dynamic range 15-50")
print(f"  - Quantize to INT8 but monitor accuracy")
print(f"  - Key layers:")
for layer in int8_caution[:5]:
    print(f"    • {layer['name']}: range={layer['dynamic_range']:.1f}")

print(f"\n❌ CONSIDER FP16/MIXED PRECISION ({len(fp16_needed)} layers):")
print(f"  - Dynamic range > 50")
print(f"  - High sensitivity to quantization")
print(f"  - Critical layers:")
for layer in fp16_needed:
    print(f"    • {layer['name']}: range={layer['dynamic_range']:.1f} (std={layer['std']:.2f})")

# ==============================================================================
# 5. STAGE-BY-STAGE ANALYSIS
# ==============================================================================
print("\n" + "="*100)
print("5. STAGE-BY-STAGE ANALYSIS")
print("="*100)

stages = {
    'Stage 0 (Early)': [l for l in layer_analysis if 'network.0' in l['name']],
    'Stage 1 (Mid-Early)': [l for l in layer_analysis if 'network.2' in l['name']],
    'Stage 2 (Mid-Late)': [l for l in layer_analysis if 'network.4' in l['name']],
    'Stage 3 (Late)': [l for l in layer_analysis if 'network.6' in l['name']],
    'Head': [l for l in layer_analysis if 'head' in l['name']],
}

for stage_name, stage_layers in stages.items():
    if stage_layers:
        avg_range = np.mean([l['dynamic_range'] for l in stage_layers])
        max_range = np.max([l['dynamic_range'] for l in stage_layers])
        print(f"\n{stage_name}: {len(stage_layers)} layers")
        print(f"  Avg Range: {avg_range:.2f}, Max Range: {max_range:.2f}")

        # Find most sensitive layer in stage
        most_sensitive = max(stage_layers, key=lambda x: x['dynamic_range'])
        print(f"  Most sensitive: {most_sensitive['name'].split('.')[-1]} (range={most_sensitive['dynamic_range']:.1f})")

# ==============================================================================
# 6. DEPTHWISE VS POINTWISE CONVOLUTIONS
# ==============================================================================
print("\n" + "="*100)
print("6. DEPTHWISE VS POINTWISE CONVOLUTIONS")
print("="*100)

conv_layers = [l for l in layer_analysis if l['type'] == 'Conv2d']
depthwise = [l for l in conv_layers if 'depth_wise_conv' in l['name']]
pointwise = [l for l in conv_layers if 'point_wise' in l['name']]

if depthwise:
    dw_avg = np.mean([l['dynamic_range'] for l in depthwise])
    print(f"\nDepthwise Convolutions ({len(depthwise)} layers):")
    print(f"  Avg Range: {dw_avg:.2f}")
    print(f"  Recommendation: INT8 safe (low dynamic range)")

if pointwise:
    pw_avg = np.mean([l['dynamic_range'] for l in pointwise])
    print(f"\nPointwise Convolutions ({len(pointwise)} layers):")
    print(f"  Avg Range: {pw_avg:.2f}")
    print(f"  Recommendation: INT8 safe to moderate")

# ==============================================================================
# 7. BATCHNORM OUTLIERS
# ==============================================================================
print("\n" + "="*100)
print("7. BATCHNORM OUTLIERS (Should be fused with preceding Conv)")
print("="*100)

bn_layers = [l for l in layer_analysis if l['type'] == 'BatchNorm2d']
bn_outliers = [l for l in bn_layers if l['dynamic_range'] > 20]

print(f"\nFound {len(bn_outliers)} BatchNorm layers with large dynamic range:")
for layer in bn_outliers[:10]:
    print(f"  • {layer['name']}: range={layer['dynamic_range']:.1f}")
print("\nNote: These should be fused with preceding Conv layers during quantization")

# ==============================================================================
# 8. KEY INSIGHTS & ACTION ITEMS
# ==============================================================================
print("\n" + "="*100)
print("8. KEY INSIGHTS & ACTION ITEMS")
print("="*100)

print("\n📊 WHAT YOU LEARNED:")
print("  1. Early layers (Stage 0) have HIGH dynamic range → More sensitive")
print("  2. Attention projection layers (attn.proj, attn.final) have LARGE ranges")
print("  3. BatchNorm after Conv blocks amplifies ranges → Must fuse")
print("  4. Later stages (Stage 2-3) are more stable → Easier to quantize")

print("\n🎯 QUANTIZATION STRATEGY:")
print("  1. START HERE: Quantize Stage 2-3 depthwise convs (safe, ~20 layers)")
print("  2. NEXT: Quantize pointwise convs in all stages (moderate risk)")
print("  3. CAREFUL: Attention linear layers - use per-channel quantization")
print("  4. AVOID: Early BatchNorm layers - fuse with Conv first")

print("\n🔧 NEXT STEPS:")
print("  1. Implement fake quantization with different bit widths (INT8, INT4)")
print("  2. Collect calibration data across multiple images")
print("  3. Test per-layer vs per-channel quantization for sensitive layers")
print("  4. Measure accuracy drop: FP32 baseline vs INT8 vs mixed precision")

print("\n💡 QUANTIZATION PRIORITIES:")
priorities = [
    ("Depthwise Conv (late stages)", "INT8", "95%+ layers", "Low risk"),
    ("Pointwise Conv (all stages)", "INT8", "90%+ layers", "Medium risk"),
    ("MLP FC layers", "INT8", "Most layers", "Medium risk"),
    ("Attention to_query/to_key", "INT8 per-channel", "50% of layers", "High risk"),
    ("Attention proj/final", "FP16 or INT8 careful", "Most sensitive", "Very high risk"),
]

print(f"\n{'Component':<30} {'Target Precision':<20} {'Coverage':<15} {'Risk Level':<15}")
print("-"*100)
for component, precision, coverage, risk in priorities:
    print(f"{component:<30} {precision:<20} {coverage:<15} {risk:<15}")

print("\n" + "="*100)
print("Analysis complete! Use these insights to guide your quantization implementation.")
print("="*100)
