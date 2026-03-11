#!/usr/bin/env python3
"""
SwiftFormer Baseline Test with Hooks

This script tests the SwiftFormer model from HuggingFace with basic PyTorch hooks
to monitor layer activations. It establishes a baseline that can be extended later
for quantization analysis.

Usage:
    python test_swiftformer_baseline.py
"""

import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import requests
import json
from collections import defaultdict


# ==============================================================================
# Hook Functions
# ==============================================================================

def create_hook(name, hook_dict):
    """
    Create a forward hook that captures layer output statistics.

    Args:
        name: Layer name for identification
        hook_dict: Dictionary to store hook results

    Returns:
        Hook function that can be registered with module.register_forward_hook()
    """
    def hook_fn(module, input, output):
        # Only process tensor outputs (some modules return tuples)
        if isinstance(output, torch.Tensor):
            stats = {
                'name': name,
                'type': module.__class__.__name__,
                'shape': list(output.shape),
                'min': output.min().item(),
                'max': output.max().item(),
                'mean': output.mean().item(),
                'std': output.std().item()
            }
            hook_dict[name] = stats
        elif isinstance(output, (tuple, list)) and len(output) > 0:
            # Handle modules that return tuples (e.g., some transformers)
            # Use the first tensor in the tuple
            for item in output:
                if isinstance(item, torch.Tensor):
                    stats = {
                        'name': name,
                        'type': module.__class__.__name__,
                        'shape': list(item.shape),
                        'min': item.min().item(),
                        'max': item.max().item(),
                        'mean': item.mean().item(),
                        'std': item.std().item()
                    }
                    hook_dict[name] = stats
                    break
    return hook_fn


def register_hooks(model, layer_types=None):
    """
    Register forward hooks on specified layer types.

    Args:
        model: PyTorch model to instrument
        layer_types: List of layer types to monitor (default: Conv2d, Linear, BatchNorm2d)

    Returns:
        tuple: (hook_dict, hook_handles)
            - hook_dict: Dictionary storing hook results
            - hook_handles: List of hook handles for cleanup
    """
    if layer_types is None:
        layer_types = [nn.Conv2d, nn.Linear, nn.BatchNorm2d]

    hook_dict = {}
    hook_handles = []

    print(f"Registering hooks for layer types: {[t.__name__ for t in layer_types]}")

    for name, module in model.named_modules():
        if any(isinstance(module, layer_type) for layer_type in layer_types):
            hook_fn = create_hook(name, hook_dict)
            handle = module.register_forward_hook(hook_fn)
            hook_handles.append(handle)

    return hook_dict, hook_handles


def remove_hooks(hook_handles):
    """
    Remove all registered hooks to prevent memory leaks.

    Args:
        hook_handles: List of hook handles returned by register_hooks()
    """
    for handle in hook_handles:
        handle.remove()


# ==============================================================================
# Output Formatting
# ==============================================================================

def print_hook_summary(hook_dict, verbosity='summary'):
    """
    Print hook statistics to console.

    Args:
        hook_dict: Dictionary of hook results
        verbosity: 'all' to print every layer, 'summary' for aggregated stats
    """
    if not hook_dict:
        print("No hook data collected!")
        return

    if verbosity == 'all':
        # Print detailed stats for every layer
        print("\nDetailed layer statistics:")
        print("-" * 80)
        for name, stats in hook_dict.items():
            print(f"\n{name} ({stats['type']}):")
            print(f"  Shape: {stats['shape']}")
            print(f"  Range: [{stats['min']:.6f}, {stats['max']:.6f}]")
            print(f"  Mean: {stats['mean']:.6f}, Std: {stats['std']:.6f}")
    else:
        # Print summary grouped by layer type
        by_type = defaultdict(list)
        for name, stats in hook_dict.items():
            by_type[stats['type']].append(stats)

        for layer_type, layers in sorted(by_type.items()):
            print(f"{layer_type}: {len(layers)} layers monitored")


def save_hook_data(hook_dict, filename='swiftformer_baseline_hooks.json'):
    """
    Save hook data to JSON file for later analysis.

    Args:
        hook_dict: Dictionary of hook results
        filename: Output filename
    """
    with open(filename, 'w') as f:
        json.dump(hook_dict, f, indent=2)
    print(f"Hook data saved to {filename}")


# ==============================================================================
# Main Execution
# ==============================================================================

def main():
    """
    Main execution function implementing the baseline test workflow:
    1. Load model from HuggingFace
    2. Load test image
    3. Register hooks
    4. Run inference
    5. Display and save results
    """
    print("=" * 80)
    print("SwiftFormer Baseline Test with Hooks")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Step 1: Load model from HuggingFace
    # -------------------------------------------------------------------------
    print("\n1. Loading model from HuggingFace...")
    model_name = 'MBZUAI/swiftformer-s'  # Official SwiftFormer-S model from MBZUAI

    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(model_name)
        model.eval()  # Set to evaluation mode
        print(f"✓ Model loaded: {model_name}")

        # Print model info
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Total parameters: {total_params:,}")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return

    # -------------------------------------------------------------------------
    # Step 2: Load test image
    # -------------------------------------------------------------------------
    print("\n2. Loading test image...")
    url = 'http://images.cocodataset.org/val2017/000000039769.jpg'

    try:
        image = Image.open(requests.get(url, stream=True).raw)
        inputs = processor(images=image, return_tensors="pt")
        print(f"✓ Image loaded: {url}")
        print(f"  Input shape: {inputs['pixel_values'].shape}")
    except Exception as e:
        print(f"✗ Error loading image: {e}")
        return

    # -------------------------------------------------------------------------
    # Step 3: Register hooks
    # -------------------------------------------------------------------------
    print("\n3. Registering hooks...")
    hook_dict, hook_handles = register_hooks(model)
    print(f"✓ Registered {len(hook_handles)} hooks on Conv2d, Linear, and BatchNorm2d layers")

    # -------------------------------------------------------------------------
    # Step 4: Run inference with hooks
    # -------------------------------------------------------------------------
    print("\n4. Running inference with hooks...")

    try:
        with torch.no_grad():
            output = model(inputs['pixel_values'])

        # Get prediction
        logits = output.logits
        predicted_class_idx = logits.argmax(-1).item()
        predicted_label = model.config.id2label[predicted_class_idx]

        # Calculate confidence (softmax probability)
        probabilities = torch.softmax(logits, dim=-1)
        confidence = probabilities[0, predicted_class_idx].item()

        print(f"\n✓ Inference complete!")
        print(f"  Predicted class: {predicted_label} (ID: {predicted_class_idx})")
        print(f"  Confidence: {confidence:.2%}")

        # Get top-5 predictions for additional context
        top5_probs, top5_indices = torch.topk(probabilities[0], 5)
        print(f"\n  Top-5 predictions:")
        for i, (prob, idx) in enumerate(zip(top5_probs, top5_indices)):
            label = model.config.id2label[idx.item()]
            print(f"    {i+1}. {label}: {prob.item():.2%}")
    except Exception as e:
        print(f"✗ Error during inference: {e}")
        remove_hooks(hook_handles)
        return

    # -------------------------------------------------------------------------
    # Step 5: Print hook summary
    # -------------------------------------------------------------------------
    print("\n5. Hook activation summary:")
    print("-" * 80)
    print_hook_summary(hook_dict, verbosity='summary')

    # -------------------------------------------------------------------------
    # Step 6: Save detailed hook data
    # -------------------------------------------------------------------------
    print("\n6. Saving hook data...")
    save_hook_data(hook_dict, 'swiftformer_baseline_hooks.json')

    # -------------------------------------------------------------------------
    # Step 7: Cleanup
    # -------------------------------------------------------------------------
    print("\n7. Cleaning up...")
    remove_hooks(hook_handles)
    print("✓ Hooks removed")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Baseline test complete!")
    print("=" * 80)
    print(f"\nOutput file: swiftformer_baseline_hooks.json")
    print(f"Contains activation statistics for {len(hook_dict)} layers")
    print("\nNext steps:")
    print("  - Inspect JSON file for layer-by-layer activation statistics")
    print("  - Extend with quantization simulation for bit width analysis")
    print("  - Add calibration data collection for PTQ preparation")


if __name__ == "__main__":
    main()
