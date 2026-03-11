#!/usr/bin/env bash
# =============================================================================
# run_experiments.sh — SwiftFormer Quantization Ablation Study
#
# Runs 4 configurations at 4/3/2-bit on linear_pw layers:
#   EXP 1 — RTN           : round-to-nearest, no Hessian, no rotation
#   EXP 2 — QuIP RTN      : rotation + Hessian calibration + rescale, RTN quant
#   EXP 3 — GPTQ (no rot) : GPTQ error compensation, NO rotation
#   EXP 4 — GPTQ + Rot    : full pipeline (rotation + Hessian + GPTQ)
#
# Usage:
#   export HF_TOKEN=hf_xxxxxxxxxxxx        # set your token first
#   bash run_experiments.sh
#
# Output JSON files:
#   eval_results_in1khf_rtn_linearpw_n1000.json
#   eval_results_in1khf_quip_linearpw_rtn_calib128_rescale_n872.json
#   eval_results_in1khf_quip_linearpw_gptq_norot_calib128_rescale_n872.json
#   eval_results_in1khf_quip_linearpw_gptq_calib128_rescale_n872.json
#   + companion _layers.json files for each QuIP run (used by plot_results.py)
# =============================================================================

set -euo pipefail

# ── Configuration ─────────────────────────────────────────────────────────────
PYTHON="python3"
SCRIPT="swiftformer_eval_pipeline.py"

TOKEN="${HF_TOKEN:?'ERROR: HF_TOKEN is not set. Run:  export HF_TOKEN=hf_your_token_here'}"

LAYERS="linear_pw"   # nn.Linear + 1×1 PW-Conv (~96% of params)
SEED=42              # same seed → identical rotation matrices across all QuIP runs
WBITS="4 3 2"

NSAMPLES_RTN=1000    # RTN uses no calibration budget
NSAMPLES_EVAL=872    # QuIP eval (calib + eval = 1000 total)
NSAMPLES_CALIB=128
DATASET="imagenet_hf"
BATCH=32

echo "======================================================================"
echo " SwiftFormer-S Quantization Ablation Study"
echo " Layers : ${LAYERS}  |  Bits : ${WBITS}  |  Seed : ${SEED}"
echo " Eval   : ${NSAMPLES_EVAL} samples  |  Calib : ${NSAMPLES_CALIB} samples"
echo "======================================================================"

# ── EXP 1: RTN Baseline ───────────────────────────────────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 1/4 — RTN Baseline"
echo "│ Round-to-nearest, per-channel min-max. No rotation, no Hessian."
echo "│ Samples: ${NSAMPLES_RTN}"
echo "└─────────────────────────────────────────────────────────────────────"
$PYTHON $SCRIPT \
  --method rtn \
  --wbits $WBITS \
  --layers $LAYERS \
  --dataset $DATASET \
  --hf_token "$TOKEN" \
  --nsamples $NSAMPLES_RTN \
  --batch_size $BATCH
echo "✓ EXP 1 done."

# ── EXP 2: QuIP RTN (rotation + rescale, no GPTQ) ────────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 2/4 — QuIP RTN  (rotation only, no GPTQ)"
echo "│ Butterfly rotation + Hessian calibration + rescale, then RTN."
echo "│ Shows how much rotation alone (no GPTQ) helps vs plain RTN."
echo "│ Eval: ${NSAMPLES_EVAL}  |  Calib: ${NSAMPLES_CALIB}  |  Seed: ${SEED}"
echo "└─────────────────────────────────────────────────────────────────────"
$PYTHON $SCRIPT \
  --method quip \
  --wbits $WBITS \
  --layers $LAYERS \
  --calib \
  --nsamples_calib $NSAMPLES_CALIB \
  --rescale \
  --seed $SEED \
  --dataset $DATASET \
  --hf_token "$TOKEN" \
  --nsamples $NSAMPLES_EVAL \
  --batch_size $BATCH
echo "✓ EXP 2 done."

# ── EXP 3: GPTQ without Rotation ─────────────────────────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 3/4 — GPTQ (no rotation)"
echo "│ Hessian calibration + rescale + GPTQ. NO butterfly rotation."
echo "│ Isolates GPTQ contribution vs rotation contribution."
echo "│ Eval: ${NSAMPLES_EVAL}  |  Calib: ${NSAMPLES_CALIB}  |  Seed: ${SEED}"
echo "└─────────────────────────────────────────────────────────────────────"
$PYTHON $SCRIPT \
  --method quip \
  --wbits $WBITS \
  --layers $LAYERS \
  --gptq \
  --no_rot \
  --calib \
  --nsamples_calib $NSAMPLES_CALIB \
  --rescale \
  --seed $SEED \
  --dataset $DATASET \
  --hf_token "$TOKEN" \
  --nsamples $NSAMPLES_EVAL \
  --batch_size $BATCH
echo "✓ EXP 3 done."

# ── EXP 4: GPTQ + Rotation (Full QuIP Pipeline) ──────────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 4/4 — GPTQ + Rotation  (full QuIP pipeline)"
echo "│ Rotation + Hessian + rescale + GPTQ — expected best result."
echo "│ Rotation makes error distribution uniform; GPTQ compensates optimally."
echo "│ Eval: ${NSAMPLES_EVAL}  |  Calib: ${NSAMPLES_CALIB}  |  Seed: ${SEED}"
echo "└─────────────────────────────────────────────────────────────────────"
$PYTHON $SCRIPT \
  --method quip \
  --wbits $WBITS \
  --layers $LAYERS \
  --gptq \
  --calib \
  --nsamples_calib $NSAMPLES_CALIB \
  --rescale \
  --seed $SEED \
  --dataset $DATASET \
  --hf_token "$TOKEN" \
  --nsamples $NSAMPLES_EVAL \
  --batch_size $BATCH
echo "✓ EXP 4 done."

echo ""
echo "======================================================================"
echo " All 4 experiments complete — generating plots..."
echo "======================================================================"

# ── Plots ─────────────────────────────────────────────────────────────────────
$PYTHON plot_results.py \
  eval_results_in1khf_rtn_linearpw_n1000.json \
  eval_results_in1khf_quip_linearpw_rtn_calib128_rescale_n872.json \
  eval_results_in1khf_quip_linearpw_gptq_norot_calib128_rescale_n872.json \
  eval_results_in1khf_quip_linearpw_gptq_calib128_rescale_n872.json \
  --output /workspace/ablation_results

echo ""
echo "======================================================================"
echo " Done! Output files:"
echo "   /workspace/ablation_results_metrics.pdf  — accuracy & metrics charts"
echo "   /workspace/ablation_results_layers.pdf   — per-layer error & rotation"
echo "   eval_results_in1khf_*.json               — raw numbers"
echo "======================================================================"
