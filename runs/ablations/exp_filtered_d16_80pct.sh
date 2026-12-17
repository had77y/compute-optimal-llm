#!/bin/bash
# =============================================================================
# Combines the two levers that each helped on their own:
#   - filtered pretraining data (my_filters.py, fixed codeparrot_comment_ratio)
#   - depth at fixed width 768 (d16, same recipe as d16_depth_test, which scored 14.56)
# Same ~80% budget target as the other depth/filter experiments.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d16_filtered}"
SFT_TAG="${SFT_TAG:-$TAG}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
mkdir -p "$NANOCHAT_BASE_DIR"

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
# Filtered sources (see configs/data/exp_filtered.json). Should already be built and cached
# by exp_filtered_d14_80pct_v2 (same config, same fingerprint) - this just confirms/skips.
python -m scripts.prepare_data --config configs/data/exp_filtered.json

# -----------------------------------------------------------------------------
# Pretraining: d16, width held at 768 (aspect-ratio 48), same budget as d16_depth_test
$LAUNCH scripts.base_train $SEP \
    --depth=16 --aspect-ratio=48 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/exp_filtered.json \
    --num-iterations=4569 --batch-size=512 \
    --device-batch-size=8 \
    --model-tag=$TAG --run=$WANDB_RUN

fi

# -----------------------------------------------------------------------------
# SFT: identical recipe to the other experiments
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json
