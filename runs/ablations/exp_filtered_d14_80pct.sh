#!/bin/bash
# =============================================================================
# Data-quality experiment: identical recipe to Botond's exp1_mix50-25-25_pretrain80pct_d14
# (d14, 80% budget, 50/25/25 mixture), but the pretraining data is built with the quality
# filters from my_filters.py (fineweb_quality, finemath_reasonable_length, codeparrot_comment_ratio).
# Isolates the effect of data filtering: same depth, same budget, same mixture ratios, same SFT recipe.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d14_filtered}"             # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-$TAG}"             # tag of the SFT checkpoint
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"     # set to 1 to reuse an existing base checkpoint $TAG
mkdir -p "$NANOCHAT_BASE_DIR"

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Data, built with the standard pipeline, filtered sources (see configs/data/exp_filtered.json)
# --force rebuilds codeparrot_filtered even though the config didn't change: only the filter's
# code did (codeparrot_comment_ratio dropped its lower bound), so the fingerprint cache would
# otherwise skip the rebuild and silently reuse the old (badly-filtered) data.
python -m scripts.prepare_data --config configs/data/exp_filtered.json --only codeparrot_filtered --force
python -m scripts.prepare_data --config configs/data/exp_filtered.json

# Tokenizer: the fixed one, already built, shared with every other run
# python -m scripts.tok_train   # tokenizer already built

# -----------------------------------------------------------------------------
# Pretraining: d14, same budget (80%) and iteration count as Botond's unfiltered d14 run
$LAUNCH scripts.base_train $SEP \
    --depth=14 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/exp_filtered.json \
    --num-iterations=4015 \
    --device-batch-size=8 \
    --model-tag=$TAG --run=$WANDB_RUN

fi

# -----------------------------------------------------------------------------
# SFT: identical recipe to the other experiments (GSM8K, MBPP, TinyGSM, SmolTalk)
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json
