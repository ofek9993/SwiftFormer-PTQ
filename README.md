# SwiftFormer-PTQ: Post-Training Quantization of SwiftFormer

Post-Training Quantization (PTQ) study on [SwiftFormer-S](https://github.com/Amshaker/SwiftFormer) (ICCV 2023), a mobile vision transformer with efficient additive attention.

We apply **QuIP** (incoherence processing with butterfly rotation) and **GPTQ** (sequential column compensation) to quantize 91.7% of the model's weights down to 4-bit and 3-bit, with minimal accuracy loss on ImageNet-1k.

> Based on the original SwiftFormer by Shaker et al. and QuIP by Chee et al.

## Key Results

| Method | Bits | Top-1 Acc | Drop from FP32 | Cosine Sim |
|--------|------|-----------|-----------------|------------|
| FP32 (baseline) | 32 | 78.2% | -- | 1.000 |
| RTN (naive rounding) | 4 | 73.4% | -4.9% | 0.683 |
| GPTQ + Rotation | 4 | **76.9%** | **-1.3%** | **0.965** |
| RTN | 3 | 6.0% | -72.3% | 0.130 |
| GPTQ + Rotation | 3 | **74.7%** | **-3.6%** | **0.878** |

4-bit quantization with the full pipeline achieves **4x weight compression** with only 1.3% accuracy drop.

## Architecture

SwiftFormer-S is a 4-stage hybrid CNN-Transformer with 6.1M parameters:

```
[224x224 image] → Stem (3x3 Conv) → Stage 1-4 (ConvEncoder + SwiftFormerEncoder) → Head → 1000 classes
```

Each stage uses:
- **ConvEncoder** blocks: DW-Conv (3x3 spatial scan) → PW-Conv (1x1 channel mixing)
- **SwiftFormerEncoder** (last block): Local representation → Efficient Additive Attention (nn.Linear) → MLP (PW-Conv)

We quantize **nn.Linear** (attention projections + classification heads) and **1x1 PW-Conv** (MLP channel mixing layers), covering 91.7% of total parameters. DW-Conv and 3x3 Conv are left in FP32 (only 8.3% of params, not worth the quantization noise).

## Quantization Pipeline

For each quantizable layer, the pipeline is:

```
FP32 weight W
    ↓
[Rescale] balance column magnitudes using Hessian diagonal
    ↓
[Rotate] W_rot = U @ W @ V^T  (butterfly rotation → spreads outliers uniformly)
    ↓
[Quantize] RTN (round independently) or GPTQ (round column-by-column, compensate errors)
    ↓
[Un-rotate] W_final = U^T @ W_quant @ V  (restore original weight space)
    ↓
Quantized weight stored back in layer
```

The Hessian H per layer is estimated from 128 calibration images via forward hooks.

See [quantization_report.pdf](quantization_report.pdf) for the full technical report with code snippets and analysis.

## Setup

### Docker (recommended)

```bash
docker build -t swiftformer_dev .
docker run -d --gpus all --name swiftformer_dev \
    -v $(pwd):/workspace \
    swiftformer_dev sleep infinity
```

### Manual

```bash
conda create --name=swiftformer python=3.9
conda activate swiftformer
pip install torch torchvision
pip install timm==0.5.4
pip install transformers datasets pillow einops scipy reportlab
```

### HuggingFace Token

You need access to ImageNet-1k on HuggingFace. Request access at [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k), then:

```bash
export HF_TOKEN=your_token_here
```

## Running Experiments

### Full ablation (all 4 methods)

```bash
# Run inside Docker:
docker exec swiftformer_dev bash /workspace/run_experiments.sh
```

This runs 4 experiments sequentially:

1. **RTN baseline** — naive round-to-nearest, no calibration
2. **QuIP RTN** — butterfly rotation + rescaling + Hessian calibration, RTN quantizer
3. **GPTQ no-rotation** — GPTQ error compensation, rescaling, no rotation
4. **GPTQ + Rotation** — full pipeline (rotation + GPTQ + calibration)

Each experiment tests 4-bit, 3-bit, and 2-bit quantization.

### Run a single experiment

```bash
# RTN baseline (no calibration needed)
docker exec swiftformer_dev python3 /workspace/swiftformer_eval_pipeline.py \
    --method rtn --wbits 4 3 2 --layers linear_pw --nsamples 1000

# Full pipeline: GPTQ + rotation + calibration
docker exec swiftformer_dev python3 /workspace/swiftformer_eval_pipeline.py \
    --method quip --wbits 4 3 --layers linear_pw \
    --gptq --calib --nsamples_calib 128 --rescale \
    --seed 42 --nsamples 872
```

### Key arguments

| Argument | Description |
|----------|-------------|
| `--method rtn/quip` | RTN = naive baseline, QuIP = rotation + Hessian pipeline |
| `--wbits 4 3 2` | Bit widths to test |
| `--layers linear_pw` | Quantize nn.Linear + 1x1 PW-Conv (91.7% of params) |
| `--gptq` | Enable GPTQ error compensation (instead of RTN) |
| `--calib` | Enable Hessian calibration with forward hooks |
| `--nsamples_calib 128` | Number of calibration images |
| `--rescale` | Enable diagonal rescaling using Hessian |
| `--no_rot` | Disable butterfly rotation (for ablation) |
| `--seed 42` | Random seed for reproducibility |
| `--nsamples 872` | Number of evaluation images |

### Generate the PDF report

```bash
docker exec swiftformer_dev pip install reportlab
docker exec swiftformer_dev python3 /workspace/generate_report.py
# Output: quantization_report.pdf
```

## File Structure

```
SwiftFormer-PTQ/
├── models/
│   └── swiftformer.py          # Model architecture (original)
├── swiftformer_eval_pipeline.py # Main entry point: load model, calibrate, quantize, evaluate
├── swiftformer_quip_ptq.py     # QuIP PTQ: layer classification, Hessian collection, quantization loop
├── method.py                   # QuantMethod base: preproc (rescale, rotation), postproc (un-rotate)
├── gptq.py                     # GPTQ: sequential column compensation using Cholesky-inverted Hessian
├── quant.py                    # Quantizer: qfn_a (min-max), qfn_b (RMS), decay mask support
├── near.py                     # Nearest (RTN) quantization method
├── hadamard_rotation.py        # Butterfly and Hadamard rotation matrix generation
├── run_experiments.sh          # Shell script to run all 4 ablation experiments
├── generate_report.py          # Generates quantization_report.pdf
├── quantization_report.pdf     # Full technical report (14 pages)
├── eval_results_*.json         # Experiment results (accuracy, cosine sim, KL div, etc.)
├── Dockerfile                  # Docker build configuration
├── main.py                     # Original SwiftFormer training/eval entry point
├── util/                       # Original utilities (engine, losses, datasets, samplers)
└── images/                     # Architecture diagrams from original repo
```

## Results Files

| File | Method |
|------|--------|
| `eval_results_in1khf_rtn_linearpw_n1000.json` | RTN baseline |
| `eval_results_in1khf_quip_linearpw_rtn_calib128_rescale_n872.json` | Rotation + RTN |
| `eval_results_in1khf_quip_linearpw_gptq_norot_calib128_rescale_n872.json` | GPTQ, no rotation |
| `eval_results_in1khf_quip_linearpw_gptq_calib128_rescale_n872.json` | GPTQ + Rotation (full) |
| Files ending in `_layers.json` | Per-layer detailed statistics |

## References

- **SwiftFormer**: Shaker et al., "Efficient Additive Attention for Transformer-based Real-time Mobile Vision Applications", ICCV 2023. [Paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Shaker_SwiftFormer_Efficient_Additive_Attention_for_Transformer-based_Real-time_Mobile_Vision_Applications_ICCV_2023_paper.pdf) | [Code](https://github.com/Amshaker/SwiftFormer)
- **QuIP**: Chee et al., "QuIP: 2-Bit Quantization of Large Language Models With Guarantees", NeurIPS 2023. [Paper](https://arxiv.org/abs/2307.13304)
- **GPTQ**: Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers", ICLR 2023. [Paper](https://arxiv.org/abs/2210.17323)

## Acknowledgements

Based on the [SwiftFormer](https://github.com/Amshaker/SwiftFormer) repository by MBZUAI. Quantization methods adapted from the [QuIP](https://github.com/jerry-chee/QuIP) repository.
