#!/usr/bin/env bash
# =============================================================================
# run_experiments.sh — SwiftFormer Quantization Ablation Study
#
# Runs 5 configurations at 4/3/2-bit, for BOTH layer modes:
#   linear    — nn.Linear only (attention layers, ~13% of params)
#   linear_pw — nn.Linear + 1×1 PW-Conv (~92% of params)
#
# EXP 1 — RTN                : round-to-nearest, no Hessian, no rotation
# EXP 2 — QuIP RTN           : rotation + Hessian calibration + rescale, RTN
# EXP 3 — GPTQ (no rot)      : GPTQ error compensation, NO rotation
# EXP 4 — GPTQ + Rot         : full pipeline (rotation + Hessian + GPTQ)
# EXP 5 — RTN + Rot, no cal  : plug-and-play rotation + RTN, data-free
#
# Usage:
#   export HF_TOKEN=hf_xxxxxxxxxxxx
#   bash run_experiments.sh
# =============================================================================

set -euo pipefail

PYTHON="python3"
SCRIPT="swiftformer_ptq.py"
TOKEN="${HF_TOKEN:?'ERROR: HF_TOKEN is not set. Run: export HF_TOKEN=hf_your_token_here'}"

SEED=42
WBITS="4 3 2"
NSAMPLES_RTN=1000
NSAMPLES_CALIB=128
NSAMPLES_EVAL=$((1000 - 128))   # 49872 eval + 128 calib = full 50K val set
DATASET="imagenet_hf"
BATCH=32

for LAYERS in linear linear_pw; do

OUTDIR="/workspace/results/${LAYERS}"
mkdir -p "$OUTDIR"

echo ""
echo "██████████████████████████████████████████████████████████████████████"
echo "  LAYER MODE: ${LAYERS}  →  results in ${OUTDIR}"
if [ "$LAYERS" = "linear" ]; then
echo "  Quantizing nn.Linear only (attn layers — ~13% of params)"
else
echo "  Quantizing nn.Linear + 1x1 PW-Conv (~92% of params)"
fi
echo "██████████████████████████████████████████████████████████████████████"

# ── EXP 1: RTN Baseline ────────────────────────────────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 1/5 [${LAYERS}] — RTN Baseline"
echo "│ Round-to-nearest, per-channel min-max. No rotation, no Hessian."
echo "└─────────────────────────────────────────────────────────────────────"
$PYTHON $SCRIPT \
  --method rtn \
  --wbits $WBITS \
  --layers $LAYERS \
  --dataset $DATASET \
  --hf_token "$TOKEN" \
  --nsamples $NSAMPLES_RTN \
  --batch_size $BATCH \
  --output_dir "$OUTDIR"
echo "✓ EXP 1 [${LAYERS}] done."

# ── EXP 2: QuIP RTN (rotation + rescale, no GPTQ) ──────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 2/5 [${LAYERS}] — QuIP RTN (rotation only, no GPTQ)"
echo "│ Butterfly rotation + Hessian calibration + rescale, then RTN."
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
  --batch_size $BATCH \
  --output_dir "$OUTDIR"
echo "✓ EXP 2 [${LAYERS}] done."

# ── EXP 3: GPTQ without Rotation ───────────────────────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 3/5 [${LAYERS}] — GPTQ (no rotation)"
echo "│ Hessian calibration + rescale + GPTQ. NO butterfly rotation."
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
  --batch_size $BATCH \
  --output_dir "$OUTDIR"
echo "✓ EXP 3 [${LAYERS}] done."

# ── EXP 4: GPTQ + Rotation (Full QuIP Pipeline) ────────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 4/5 [${LAYERS}] — GPTQ + Rotation (full QuIP pipeline)"
echo "│ Rotation + Hessian + rescale + GPTQ — expected best result."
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
  --batch_size $BATCH \
  --output_dir "$OUTDIR"
echo "✓ EXP 4 [${LAYERS}] done."

# ── EXP 5: RTN + Rotation, data-free ───────────────────────────────────────
echo ""
echo "┌─────────────────────────────────────────────────────────────────────"
echo "│ EXP 5/5 [${LAYERS}] — RTN + Rotation, data-free"
echo "│ Rotate → RTN qfn_b → unrotate. No calibration, no GPTQ."
echo "└─────────────────────────────────────────────────────────────────────"
$PYTHON $SCRIPT \
  --method quip \
  --wbits $WBITS \
  --layers $LAYERS \
  --rescale \
  --seed $SEED \
  --dataset $DATASET \
  --hf_token "$TOKEN" \
  --nsamples $NSAMPLES_RTN \
  --batch_size $BATCH \
  --output_dir "$OUTDIR"
echo "✓ EXP 5 [${LAYERS}] done."

echo ""
echo "══════════════════════════════════════════════════════════════════════"
echo "  All 5 experiments done for: ${LAYERS}  →  results in ${OUTDIR}"
echo "══════════════════════════════════════════════════════════════════════"

done  # end layer mode loop

# ── Final summary table ────────────────────────────────────────────────────
echo ""
echo "======================================================================"
echo " FINAL SUMMARY — linear vs linear_pw at 4/3/2-bit"
echo "======================================================================"

$PYTHON - <<'PYEOF'
import json, os

NSAMPLES_RTN  = 1000
NSAMPLES_EVAL = 1000 - 128   # 872
configs = [
    ("RTN",             f"eval_results_in1khf_rtn_{{mode}}_n{NSAMPLES_RTN}.json"),
    ("QuIP RTN+calib",  f"eval_results_in1khf_quip_{{mode}}_rtn_calib128_rescale_n{NSAMPLES_EVAL}.json"),
    ("GPTQ no-rot",     f"eval_results_in1khf_quip_{{mode}}_gptq_norot_calib128_rescale_n{NSAMPLES_EVAL}.json"),
    ("GPTQ+Rot",        f"eval_results_in1khf_quip_{{mode}}_gptq_calib128_rescale_n{NSAMPLES_EVAL}.json"),
    ("RTN+Rot datafree",f"eval_results_in1khf_quip_{{mode}}_rtn_datafree_rescale_n{NSAMPLES_RTN}.json"),
]
modes = [("linear",    "linearonly", "/workspace/results/linear"),
         ("linear_pw", "linearpw",   "/workspace/results/linear_pw")]

print("%-20s %-10s  %7s  %7s  %6s  %7s  %6s  %7s" % (
    "Method", "Layers", "FP32", "4-bit", "drop", "3-bit", "drop", "2-bit"))
print("-" * 85)

for label, fname_tpl in configs:
    for mode_name, mode_tag, mode_dir in modes:
        fname = os.path.join(mode_dir, fname_tpl.format(mode=mode_tag))
        if not os.path.exists(fname):
            print("%-20s %-10s  (missing)" % (label, mode_name))
            continue
        with open(fname) as f:
            d = json.load(f)
        fp32 = d.get("fp32_accuracy", 0) * 100
        br   = d.get("bitwidth_results", {})
        r4   = br.get("4", {}).get("quant_accuracy", 0) * 100
        d4   = br.get("4", {}).get("accuracy_drop",  0) * 100
        r3   = br.get("3", {}).get("quant_accuracy", 0) * 100
        d3   = br.get("3", {}).get("accuracy_drop",  0) * 100
        r2   = br.get("2", {}).get("quant_accuracy", 0) * 100
        print("%-20s %-10s  %6.2f%%  %6.2f%%  %5.2f%%  %6.2f%%  %5.2f%%  %6.2f%%" % (
            label, mode_name, fp32, r4, d4, r3, d3, r2))
    print()
PYEOF

echo "======================================================================"
echo " Done! JSON files: eval_results_in1khf_*linear*.json"
echo "======================================================================"
