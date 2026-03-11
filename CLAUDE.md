# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

SwiftFormer is a PyTorch implementation of "Efficient Additive Attention for Transformer-based Real-time Mobile Vision Applications" (ICCV 2023). The model achieves state-of-the-art performance for mobile vision with efficient additive attention that replaces quadratic matrix multiplication with linear element-wise operations.

## Setup and Environment

### Installation
```bash
conda create --name=swiftformer python=3.9
conda activate swiftformer
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install timm==0.5.4
pip install coremltools==5.2.0  # For iOS deployment
```

### Data Preparation
ImageNet data structure expected:
```
/path/to/imagenet/
  ├── train/
  └── val/
```

## Common Commands

### Training

**Multi-GPU training (8 GPUs):**
```bash
sh dist_train.sh /path/to/imagenet 8
```

**Training specific model variants:**
- SwiftFormer-XS: `python -m torch.distributed.launch --nproc_per_node=8 --use_env main.py --model SwiftFormer_XS --aa="" --mixup 0 --cutmix 0 --data-path /path/to/imagenet --output_dir SwiftFormer_XS_results`
- SwiftFormer-S: `python -m torch.distributed.launch --nproc_per_node=8 --use_env main.py --model SwiftFormer_S --mixup 0 --cutmix 0 --data-path /path/to/imagenet --output_dir SwiftFormer_S_results`
- SwiftFormer-L1/L3: Same pattern but with `--model SwiftFormer_L1` or `SwiftFormer_L3` (mixup/cutmix/AA enabled)

**Multi-node training (Slurm):**
```bash
sbatch slurm_train.sh /path/to/imagenet SwiftFormer_XS
```

### Testing/Evaluation

```bash
sh dist_test.sh /path/to/imagenet SwiftFormer_XS weights/SwiftFormer_XS_ckpt.pth 8
```

Or directly:
```bash
python -m torch.distributed.launch --nproc_per_node=8 --use_env main.py --model SwiftFormer_XS --resume /path/to/checkpoint.pth --eval --data-path /path/to/imagenet
```

## Architecture Overview

### Model Hierarchy
SwiftFormer follows a 4-stage hierarchical architecture:

```
Input (224x224x3)
  ↓
Stem (Conv downsampling to H/4 x W/4)
  ↓
Stage 1: ConvEncoders + [SwiftFormerEncoder] → Embedding (downsample)
  ↓
Stage 2: ConvEncoders + [SwiftFormerEncoder] → Embedding (downsample)
  ↓
Stage 3: ConvEncoders + [SwiftFormerEncoder] → Embedding (downsample)
  ↓
Stage 4: ConvEncoders + [SwiftFormerEncoder]
  ↓
Global Average Pooling → Classification Head
```

### Key Components

**EfficientAdditiveAttnetion** ([models/swiftformer.py:141](models/swiftformer.py#L141)):
- Core innovation replacing standard self-attention's O(N²) complexity with O(N)
- Uses global query generation via learnable weights and pooling
- Element-wise multiplication instead of matrix multiplication
- Normalizes query/key before computing attention weights

**SwiftFormerEncoder** ([models/swiftformer.py:225](models/swiftformer.py#L225)):
- Complete encoder block: Local Representation → Efficient Attention → MLP
- Used only as the final block(s) in each stage (controlled by `vit_num` parameter)
- Includes layer scaling for stable training

**ConvEncoder** ([models/swiftformer.py:65](models/swiftformer.py#L65)):
- Lightweight convolutional block used in early parts of each stage
- Depth-wise 3x3 conv → BatchNorm → Point-wise convs with GELU activation
- Provides local feature extraction before attention

**Stage Function** ([models/swiftformer.py:268](models/swiftformer.py#L268)):
- Constructs each stage with a mix of ConvEncoders and SwiftFormerEncoders
- Last `vit_num` blocks use SwiftFormerEncoder (attention), others use ConvEncoder
- Progressive depth increase: XS[3,3,6,4], S[3,3,9,6], L1[4,3,10,5], L3[4,4,12,6]

### Model Variants

Defined via `SwiftFormer_width` and `SwiftFormer_depth` dictionaries ([models/swiftformer.py:14-26](models/swiftformer.py#L14-L26)):

| Model | Widths | Depths | Params | Notes |
|-------|--------|--------|--------|-------|
| XS | [48,56,112,220] | [3,3,6,4] | 3.5M | No AA, mixup, cutmix |
| S | [48,64,168,224] | [3,3,9,6] | 6.1M | No mixup, cutmix |
| L1 | [48,96,192,384] | [4,3,10,5] | 12.1M | Full augmentations |
| L3 | [64,128,320,512] | [4,4,12,6] | 28.5M | Full augmentations |

## Code Organization

- **[main.py](main.py)**: Training/evaluation entry point with argument parsing, data loading, optimizer/scheduler setup, and training loop
- **[models/swiftformer.py](models/swiftformer.py)**: Model architecture definitions, registered with timm's `@register_model`
- **[util/engine.py](util/engine.py)**: `train_one_epoch()` and `evaluate()` functions
- **[util/losses.py](util/losses.py)**: `DistillationLoss` for knowledge distillation support
- **[util/datasets.py](util/datasets.py)**: Dataset builders for ImageNet, CIFAR, iNaturalist
- **[util/samplers.py](util/samplers.py)**: `RASampler` for repeated augmentation
- **[util/utils.py](util/utils.py)**: Distributed training utilities, metric logging

## Important Training Details

### Augmentation Configuration
- **XS**: Auto Augment disabled (`--aa=""`), no mixup/cutmix (`--mixup 0 --cutmix 0`)
- **S**: Auto Augment enabled (default), no mixup/cutmix
- **L1/L3**: Full augmentation (AA, mixup, cutmix enabled)

### Model Registration
Models are registered with timm via `@register_model` decorator and can be created using:
```python
from timm.models import create_model
model = create_model('SwiftFormer_XS', num_classes=1000, pretrained=False)
```

### Distillation Support
Knowledge distillation is supported via `--distillation-type` (none/soft/hard) with a teacher model. The `DistillationLoss` wrapper handles both student loss and distillation loss.

### Key Training Parameters
- Optimizer: AdamW (default lr=2e-3, weight decay=0.025)
- Scheduler: Cosine annealing with warmup
- Gradient clipping: AGC mode with clip value 0.01
- Model EMA: Enabled by default (decay=0.99996)
- Epochs: 300 (evaluation every 20 epochs)
- Batch size: 128 per GPU (recommend 16-GPU with BS 128 or 8-GPU with BS 256 for paper results)

### Distributed Training
Uses PyTorch DDP via `torch.distributed.launch`. The `utils.init_distributed_mode(args)` handles distributed setup automatically via environment variables (`--dist_url env://`).

## Model Output Modes

The SwiftFormer model supports two modes controlled by `fork_feat` parameter:

1. **Classification mode** (`fork_feat=False`, default): Returns class logits
   - Single head or dual head (main + distillation) based on `distillation` flag
   - Uses global average pooling before classification head

2. **Feature extraction mode** (`fork_feat=True`): Returns multi-scale features from 4 stages
   - Used for downstream tasks (detection, segmentation)
   - Returns list of feature maps from `out_indices = [0, 2, 4, 6]`
