#!/usr/bin/env bash
# scripts/reproduce_table_iv.sh
# Reproduces the main results table (Table IV) of FedHealth-SSL @ ICDM 2026.
#
# Usage:
#   bash scripts/reproduce_table_iv.sh [SEEDS]
#
# Default: 5 seeds × 5 tasks. Total budget: ~44 GPU-hours on 4×A100-40GB.

set -euo pipefail

SEEDS=${1:-"0 1 2 3 4"}
TASKS=("mortality" "sepsis" "readmission" "los" "phenotyping")

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

# 0. Sanity check
python -c "import torch, flwr, opacus, hydra; print('env OK', torch.__version__)"

# 1. Federated SSL pre-training (one-shot; ~41 h)
if [[ ! -f release/checkpoints/ssl_pretrained.pt ]]; then
  echo ">>> [1/3] Pre-training federated SSL encoder under (eps=2, delta=1e-5)..."
  python -m src.federated.server --config configs/ssl/pretrain.yaml &
  SERVER_PID=$!
  sleep 5
  for SITE in mimic_iv eicu cinc2012; do
    python -m src.federated.client --site "$SITE" --config configs/ssl/pretrain.yaml &
  done
  wait $SERVER_PID
  echo ">>> Pre-training done. Checkpoint: release/checkpoints/ssl_pretrained.pt"
else
  echo ">>> [1/3] SSL checkpoint found, skipping pre-training."
fi

# 2. Fine-tune all (task, seed) pairs
echo ">>> [2/3] Fine-tuning ${#TASKS[@]} tasks x $(echo "$SEEDS" | wc -w) seeds..."
for TASK in "${TASKS[@]}"; do
  for SEED in $SEEDS; do
    OUT="runs/finetune/${TASK}_seed${SEED}"
    if [[ -f "$OUT/best.pt" ]]; then
      echo "    - $TASK seed=$SEED already trained; skipping."
      continue
    fi
    python -m src.train_finetune \
      task="$TASK" \
      seed="$SEED" \
      ssl_ckpt=release/checkpoints/ssl_pretrained.pt \
      hydra.run.dir="$OUT"
  done
done

# 3. Evaluate + aggregate into the paper-format table
echo ">>> [3/3] Aggregating results..."
python -m src.eval \
  --runs runs/finetune \
  --tasks mortality sepsis readmission los phenotyping \
  --seeds $SEEDS \
  --emit table_iv \
  --output reports/table_iv_reproduced.md

echo
echo "================================================================"
echo "  Reproduction complete. Table IV is written to:"
echo "  reports/table_iv_reproduced.md"
echo "  Compare against the paper - all entries should match within"
echo "  the reported std (<= 0.012 AUROC / 0.015 AUPRC)."
echo "================================================================"
