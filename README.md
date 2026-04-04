# SwiftFormer-PTQ: Post-Training Quantization with QuIP

Post-Training Quantization (PTQ) research on [SwiftFormer-S](https://github.com/Amshaker/SwiftFormer) (Shaker et al., ICCV 2023), a mobile vision transformer with efficient additive attention. We apply **QuIP** (incoherence processing with butterfly rotation) and **GPTQ** (sequential column-wise error compensation) to quantize the model's linear weights to 4-bit and 3-bit INT, evaluated on the full ImageNet-1k validation set (50K images).

> Based on the original [SwiftFormer](https://github.com/Amshaker/SwiftFormer) by Shaker et al. and [QuIP](https://github.com/jerry-chee/QuIP) by Chee et al.

---

## Key Results

FP32 baseline: **78.59%** Top-1 accuracy on ImageNet-1k (50K val).

### Scope: `linear_pw` — nn.Linear + 1×1 PW-Conv (92% of params)

| Method | Bits | Top-1 Acc | Drop | Cosine Sim |
|--------|------|-----------|------|------------|
| FP32 baseline | 32 | 78.59% | — | 1.000 |
| RTN (no calibration) | 4 | 70.13% | -8.46% | 0.681 |
| QuIP-RTN (rot + rescale) | 4 | 73.44% | -5.16% | 0.844 |
| GPTQ, no rotation | 4 | 76.86% | -1.73% | 0.946 |
| **GPTQ + Rotation** | **4** | **77.48%** | **-1.11%** | **0.965** |
| RTN data-free | 4 | 73.51% | -5.08% | 0.826 |
| RTN (no calibration) | 3 | 6.14% | -72.45% | 0.132 |
| QuIP-RTN (rot + rescale) | 3 | 50.88% | -27.71% | 0.578 |
| GPTQ, no rotation | 3 | 66.30% | -12.29% | 0.736 |
| **GPTQ + Rotation** | **3** | **74.21%** | **-4.38%** | **0.877** |
| RTN data-free | 3 | 55.72% | -22.87% | 0.581 |

### Scope: `linear` — nn.Linear only (13% of params, attention + head)

| Method | Bits | Top-1 Acc | Drop | Cosine Sim |
|--------|------|-----------|------|------------|
| FP32 baseline | 32 | 78.59% | — | 1.000 |
| RTN | 4 | 76.63% | -1.96% | 0.795 |
| **GPTQ + Rotation** | **4** | **78.47%** | **-0.12%** | **0.991** |
| RTN | 3 | 65.16% | -13.44% | 0.474 |
| **GPTQ + Rotation** | **3** | **78.11%** | **-0.49%** | **0.969** |
| **GPTQ + Rotation** | **2** | **74.85%** | **-3.74%** | **0.827** |

**Key takeaway:** Full pipeline (GPTQ + Rotation) on `linear_pw` scope achieves **4× weight compression** at 4-bit with only 1.1% accuracy drop. Restricting to `linear` only reaches near-lossless 4-bit (0.12% drop) and surprisingly robust 2-bit (3.74% drop).

---

## Architecture

SwiftFormer-S is a 4-stage hierarchical hybrid CNN-Transformer with 6.1M parameters. It extends EfficientFormer by replacing average pooling with an efficient additive attention mechanism.

### Stage Structure

Each of the 4 stages applies:
- Several **ConvEncoder** blocks — depthwise 3×3 convolution for local spatial feature extraction, followed by pointwise 1×1 convolutions for channel mixing, with BatchNorm and GELU
- One or more **SwiftFormerEncoder** blocks at the end of each stage — containing a Local Representation module, the Efficient Additive Attention layer, and an MLP built from 1×1 PW-Conv

### Efficient Additive Attention

The core innovation is replacing standard self-attention (O(N²) complexity) with an O(N) additive formulation:

```
α_i  = Q_i · w_a / √d            # scalar attention score per token
q    = Σ α_i · Q_i               # global query aggregation
A_i  = K_i · q (element-wise)    # context without explicit key-query matmul
out  = Q̂_i + T(A_i)              # residual combination
```

`w_a` is a learnable parameter shared across tokens. `Q̂` is a local projection of Q via depth-wise conv. This eliminates the quadratic key-query product that dominates standard attention.

### Which Layers We Quantize

| Layer type | Where | Quantizable? | Reason |
|------------|-------|--------------|--------|
| `nn.Linear` | Attention projections, classification head | Yes (`linear` scope) | Standard matrix multiply — rotation valid |
| 1×1 `Conv2d` (PW-Conv) | ConvEncoder and MLP | Yes (`linear_pw` scope) | Mathematically equivalent to Linear — rotation valid |
| Depthwise 3×3 `Conv2d` | ConvEncoder | No | Spatial kernel — rotation would mix spatial positions |
| Stem 3×3 `Conv2d` | Input downsampling | No | Same reason |

The `classify_layer()` function in `swiftformer_ptq.py` determines this automatically by checking kernel size and whether the conv is depthwise (groups == in_channels).

---

## Quantization Pipeline

For each quantizable layer the following steps are applied offline:

```
FP32 weights  W  [out × in]
      │
      ▼
  [1] Diagonal Rescaling
      Scale each column j of W by  s_j = ⁴√(H_jj / diag(WᵀW)_j)
      where H = (1/N) Σ xᵢxᵢᵀ  is the Hessian estimated from calibration data.
      This balances weight magnitude against input activation importance,
      making outliers proportionally smaller before rotation.
      │
      ▼
  [2] Butterfly Rotation
      W_rot = U @ W @ Vᵀ
      U and V are random orthogonal matrices constructed via a Kronecker product
      of two smaller matrices:  U = U_L ⊗ U_R
      This spreads weight energy uniformly across all coordinates,
      making the distribution approximately Gaussian — ideal for quantization.
      │
      ▼
  [3] Quantization
      RTN: round each weight independently to nearest integer
      GPTQ: quantize column-by-column, using the Cholesky-inverted Hessian
            to propagate rounding error to remaining unquantized columns
      Quantizer: qfn_b (RMS-based scale = 2.4 × √mean(w²)) after rotation,
                 qfn_a (min-max) for non-rotated layers
      │
      ▼
  [4] Un-rotate (offline, experimental mode)
      W_final = Uᵀ @ W_quant @ V
      Restores original weight space so the quantized layer can be
      dropped in as a replacement with no changes to the model graph.
      In real deployment you would store rotated INT4 weights + U,V factors
      and un-rotate at inference time (O(n√n) overhead per layer).
```

**Hessian calibration**: 128 images from ImageNet training split are streamed through the model using forward hooks. Each hook accumulates `H += x @ xᵀ` for the input activations at that layer.

### What does "Hessian diagonal" actually tell us?

The Hessian `H` here is the second-order sensitivity of the quantization loss to each weight. Its diagonal entry `H_jj` is large when the j-th input channel frequently carries high-magnitude activations — meaning rounding errors in that column cost more in the final output. It is estimated cheaply: run 128 real images through the model and average `xᵀx` at each layer's input.

### Rescaling vs Rotation — what is the difference?

Both steps try to reduce quantization error, but they work on completely different things.

**Diagonal rescaling** only adjusts the *amplitude* of each column — it multiplies every weight in column j by a single scalar. Values stay in their original positions; no mixing happens:

```
Before rescaling:   W = [ 0.01  8.50  0.02 ]
                        [ 0.01  8.60  0.03 ]    ← column 1 is a huge outlier

After rescaling:    W = [ 0.10  0.85  0.09 ]
                        [ 0.10  0.86  0.12 ]    ← columns balanced, no mixing
```

The scale factors come from the Hessian: columns that are *both* large in weight magnitude *and* frequently activated get shrunk the most, because they contribute most to quantization error.

**Butterfly rotation** then *mixes* every value with every other value via a matrix multiply. The goal is to destroy the outlier structure entirely — after rotation, no single coordinate dominates:

```
Before rotation (after rescaling):
  w = [ 0.10,  0.85,  0.09,  0.86, ... ]   ← one coordinate still large

After W_rot = U @ W @ Vᵀ:
  w = [ 0.42,  0.39,  0.41,  0.38, ... ]   ← energy spread evenly
```

A uniform distribution is much easier to quantize — the quantization grid fits the actual range, so rounding errors are small everywhere instead of large at outlier coordinates.

**Summary**: Rescaling says "make important columns proportionally smaller." Rotation says "mix everything so there are no special columns left." They are complementary: rescaling first removes the amplitude imbalance, then rotation removes the positional structure.

### Why butterfly rotation and not Hadamard?

Hadamard rotation has zero memory overhead and O(n log n) compute, but it only works when the dimension is `K × 2^m` for a small set of K values. SwiftFormer's channel dimensions (48, 64, 168, 224, 672) do not satisfy this for most layers. The Kronecker butterfly construction works for any dimension by factoring `n = p × q` and storing two matrices of total size p² + q² ≈ 2n parameters.

---

## What This Work Adds

The original SwiftFormer repository contains `main.py` (a distributed training script using DDP, Slurm, and timm) and the `models/` and `util/` packages. Everything below was added for this PTQ study:

| File | Purpose |
|------|---------|
| `swiftformer_ptq.py` | Full PTQ pipeline: HuggingFace model loading, streaming ImageNet eval, Hessian collection with forward hooks, per-layer quantization loop, multi-bitwidth evaluation, JSON result export |
| `quip/__init__.py` | Package exports for quantization modules |
| `quip/method.py` | `QuantMethod` base class: `preproc()` applies rescaling + butterfly rotation; `postproc()` un-rotates; supports Conv2d by flattening [out,in,1,1]→[out,in] |
| `quip/gptq.py` | `GPTQ` class: Hessian-guided column-by-column quantization with Cholesky-inverted Hessian and numerical damping |
| `quip/near.py` | `Nearest` class: simple RTN quantization |
| `quip/quant.py` | `Quantizer`: min-max (`qfn_a`) and RMS symmetric (`qfn_b`) scale finding; bitwise fault injection masks (`stuck_at_0`, `stuck_at_1`) for hardware fault simulation |
| `run_experiments.sh` | Bash script running all 5 ablation experiments across both layer scopes and 3 bit-widths |

**Key modification to QuIP**: The original QuIP code targets LLM `nn.Linear` layers only. We extended `QuantMethod.preproc()` and `postproc()` in `quip/method.py` to handle `nn.Conv2d` with 1×1 kernels — weights are reshaped from `[out, in, 1, 1]` to `[out, in]` before the rotation/quantization pipeline, then reshaped back.

---

## Code Walkthrough

The entire pipeline lives in `swiftformer_ptq.py`. `main()` is the entry point and calls everything in order.

### Step 1 — Load model from HuggingFace

```python
model = AutoModelForImageClassification.from_pretrained("MBZUAI/swiftformer-s")
```

Loads the pretrained SwiftFormer-S checkpoint directly from HuggingFace. No local weights needed. The model is a standard PyTorch `nn.Module` — all hooks and modifications are done on this live object in memory, the class definition is never touched.

### Step 2 — Stream ImageNet from HuggingFace

```python
calib_loader, eval_loader = build_dataloaders(args)
```

`build_dataloaders()` opens a streaming connection to `ILSVRC/imagenet-1k` using your HF token — no full 150GB download. It fetches exactly `n_calib + n_eval` images in one pass, materialises them as a Python list, then slices:
- `items[:n_calib]` → `calib_loader` (128 images for Hessian collection)
- `items[n_calib:]` → `eval_loader` (up to 49872 images for accuracy measurement)

Both loaders apply standard ImageNet preprocessing: resize → center crop → normalise with the dataset-wide mean/std. These exact numbers are what SwiftFormer was trained on — wrong values here collapse accuracy.

### Step 3 — FP32 baseline

```python
fp32_logits, fp32_acc = evaluate(copy.deepcopy(model), eval_loader, device)
```

Runs the unquantized model on the full eval set. The raw logits `[N, 1000]` are saved — later `compute_metrics()` diffs the FP32 and quantized logit tensors directly, so FP32 inference only runs once regardless of how many bitwidths are tested.

### Step 4 — Per-bitwidth quantization loop

For each bit-width in `--wbits`:

```python
quant_model = copy.deepcopy(model)   # fresh FP32 copy each time
quantize_model(quant_model, wbits, ...)
quant_logits, quant_acc = evaluate(quant_model, eval_loader, device)
metrics = compute_metrics(fp32_logits, quant_logits, fp32_acc, quant_acc)
```

The model is deep-copied so each bitwidth experiment starts from clean FP32 weights. The seed is reset before each run so butterfly rotation matrices are identical across bitwidths — making results directly comparable.

### Step 5 — Layer classification: `classify_layer()`

Before quantizing anything, `find_quantizable_layers()` walks `model.named_modules()` and calls `classify_layer()` on each module:

```python
def classify_layer(name, module, layers):
    if isinstance(module, nn.Linear):
        return True                              # always quantize
    if isinstance(module, nn.Conv2d) and layers == 'linear_pw':
        is_pointwise = (module.kernel_size == (1,1) and
                        module.groups != module.in_channels)
        return is_pointwise                      # PW-Conv only
    return False                                 # skip everything else
```

`--layers linear` → only `nn.Linear` (18 layers, ~13% of params)  
`--layers linear_pw` → adds 1×1 PW-Conv on top (total ~92% of params)

DW-Conv and 3×3 Conv are always skipped — rotation mixes values across spatial positions, which is geometrically incorrect for those layer types.

### Step 6 — Hessian collection: `collect_hessians()`

When `--calib` is set, PyTorch forward hooks are registered on every quantizable layer **before any quantization happens**:

```python
def hook(module, inp, out):
    qm.add_batch(inp[0].data, out.data)   # H += xᵀx inside add_batch

module.register_forward_hook(hook)
```

128 calibration images are then run through the model normally. Each hook fires automatically and accumulates `H += xᵀx` into the `QuantMethod` wrapper object `qm` that lives alongside the module. After all images are processed the hooks are removed — the model is untouched. This works on any pretrained model without modifying its source code, because `register_forward_hook` is a standard PyTorch runtime feature available on every `nn.Module`.

### Step 7 — Per-layer quantization: `_quantize_one_layer()`

Each quantizable layer goes through four steps inside `quip/`:

```
preproc()      rescale columns using H diagonal
               W_rot = U @ W @ Vᵀ  (butterfly rotation)

fasterquant()  RTN: round each weight to nearest integer
               GPTQ: column-by-column with Cholesky-inverted H

postproc()     W = Uᵀ @ W_quant @ V  (un-rotate)
               reshape back to [out,in,1,1] if Conv2d
```

`preproc()` and `postproc()` live in `quip/method.py`. `fasterquant()` is implemented in `quip/gptq.py` (GPTQ) or `quip/near.py` (RTN). After `postproc()`, the layer's `weight.data` is replaced in-place with the quantized weights — the model graph is unchanged.

### Step 8 — Metrics and output

`compute_metrics()` compares the two logit tensors `[N, 1000]` and returns: accuracy drop, cosine similarity, KL divergence, logit MAE, Top-1 and Top-5 prediction consistency.

Results are written to a JSON file whose name encodes the full experiment config, e.g.:  
`eval_results_in1khf_quip_linearpw_gptq_calib128_rescale_n49872.json`

---

## Setup

### Requirements

```bash
conda create --name=swiftformer python=3.9
conda activate swiftformer
pip install torch torchvision
pip install timm==0.5.4
pip install transformers datasets pillow einops scipy
```

### HuggingFace Token

ImageNet-1k on HuggingFace requires access approval. Request it at [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k), then set:

```bash
export HF_TOKEN=your_token_here
# or pass --hf_token your_token_here on the CLI
```

---

## Running Experiments

### Full ablation

```bash
bash run_experiments.sh
```

This runs 5 experiments × 2 layer scopes × 3 bit-widths = 30 configurations:

| Experiment | Method | Rotation | Calibration | GPTQ |
|-----------|--------|----------|-------------|------|
| RTN baseline | `rtn` | No | No | No |
| QuIP-RTN | `quip` | Yes | Yes (128) | No |
| GPTQ no-rotation | `quip` | No | Yes (128) | Yes |
| GPTQ + Rotation | `quip` | Yes | Yes (128) | Yes |
| RTN data-free | `quip` | Yes | No | No |

### Single run

```bash
python swiftformer_ptq.py \
  --method quip \
  --layers linear_pw \
  --wbits 4 3 \
  --gptq \
  --calib \
  --nsamples_calib 128 \
  --rescale \
  --nsamples 49872 \
  --seed 42 \
  --output_dir results/linear_pw
```

### Key arguments

| Argument | Description |
|----------|-------------|
| `--method rtn/quip` | `rtn`: naive round-to-nearest; `quip`: enables rotation + Hessian pipeline |
| `--layers linear/linear_pw` | Which layer types to quantize |
| `--wbits 4 3 2` | Bit-widths to evaluate (space-separated, runs each in sequence) |
| `--gptq` | Use GPTQ error compensation instead of RTN within the QuIP pipeline |
| `--calib` | Collect Hessians from calibration data (required for rescaling and GPTQ) |
| `--nsamples_calib 128` | Number of calibration images |
| `--rescale` | Apply diagonal rescaling using Hessian diagonal |
| `--no_rot` | Skip butterfly rotation (for ablation — rescale only) |
| `--nsamples N` | Number of evaluation images (use 49872 for full 50K val) |
| `--seed 42` | Random seed for reproducibility |
| `--output_dir PATH` | Directory to write result JSON files |

### Output format

Each run produces a JSON file, e.g. `eval_results_in1khf_quip_linearpw_gptq_calib128_rescale_n49872.json`:

```json
{
  "model": "MBZUAI/swiftformer-s",
  "method": "quip",
  "layers": "linear_pw",
  "fp32_accuracy": 0.78594,
  "bitwidth_results": {
    "4": {
      "quant_accuracy": 0.7748,
      "accuracy_drop": 0.0111,
      "cosine_similarity": 0.965,
      "kl_divergence": 0.123,
      "logit_mae": 0.234,
      "top1_consistency": 0.956,
      "top5_consistency": 0.991
    }
  }
}
```

A matching `_layers.json` file contains the same metrics broken down per layer.

---

## File Structure

```
SwiftFormer-PTQ/
├── models/
│   └── swiftformer.py          # Original SwiftFormer model architecture (unchanged)
├── util/                       # Original training utilities (engine, losses, datasets, samplers)
├── quip/
│   ├── __init__.py             # Exports: Quantizer, QuantMethod, Nearest, GPTQ
│   ├── method.py               # QuantMethod base: preproc (rescale + rotate), postproc (un-rotate)
│   ├── gptq.py                 # GPTQ: Cholesky-inverted Hessian, column-by-column compensation
│   ├── near.py                 # Nearest: RTN quantization wrapper
│   └── quant.py                # Quantizer: qfn_a (min-max), qfn_b (RMS), fault injection masks
├── swiftformer_ptq.py          # Main PTQ pipeline (added — see above)
├── run_experiments.sh          # 5-experiment ablation script (added)
├── main.py                     # Original SwiftFormer training/eval entry point (unchanged)
└── README.md                   # This file
```

Results are written to `results/linear/` and `results/linear_pw/` (gitignored).

---

## References

- **SwiftFormer**: Shaker et al., "Efficient Additive Attention for Transformer-based Real-time Mobile Vision Applications", ICCV 2023. [Paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Shaker_SwiftFormer_Efficient_Additive_Attention_for_Transformer-based_Real-time_Mobile_Vision_Applications_ICCV_2023_paper.pdf) | [Code](https://github.com/Amshaker/SwiftFormer)
- **QuIP**: Chee et al., "QuIP: 2-Bit Quantization of Large Language Models With Guarantees", NeurIPS 2023. [Paper](https://arxiv.org/abs/2307.13304) | [Code](https://github.com/jerry-chee/QuIP)
- **GPTQ**: Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-Trained Transformers", ICLR 2023. [Paper](https://arxiv.org/abs/2210.17323)

## Acknowledgements

Built on the [SwiftFormer](https://github.com/Amshaker/SwiftFormer) repository (MBZUAI). Quantization methods adapted from the [QuIP](https://github.com/jerry-chee/QuIP) repository.
