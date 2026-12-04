#!/bin/bash
# =============================================================================
# The corrected data filter, at the SAME architecture and budget as Botond's
# best unfiltered run (d14@95%, default width ~960, num-iterations=4768).
# This is the cleanest test of the filter: identical recipe, only data differs.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d14_filtered_95pct}"
SFT_TAG="${SFT_TAG:-$TAG}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
mkdir -p "$NANOCHAT_BASE_DIR"

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
# Filtered sources (see configs/data/exp_filtered.json). Should already be built and cached.
python -m scripts.prepare_data --config configs/data/exp_filtered.json

# -----------------------------------------------------------------------------
# Pretraining: d14, default width (~960, like Botond's d14@80%/95%), same
# num-iterations as his d14@95% run, so the only variable is the filtered data.
$LAUNCH scripts.base_train $SEP \
    --depth=14 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/exp_filtered.json \
    --num-iterations=4768 \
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
