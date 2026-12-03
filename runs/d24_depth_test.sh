#!/bin/bash
# =============================================================================
# Depth ablation: width held fixed at 768 (same as d12/d14/d16/d20), only depth varies.
# Same ~80% budget target as d14_depth_test / d16_depth_test (pretrain_flops ~= 2.35e18),
# same mixture as Botond's exp1_mix50-25-25_moredata, same SFT recipe.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-d24_depth_test}"
SFT_TAG="${SFT_TAG:-$TAG}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
mkdir -p "$NANOCHAT_BASE_DIR"

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_PRETRAIN" ]; then
python -m scripts.prepare_data --config configs/data/exp1_mix50-25-25_moredata.json

# -----------------------------------------------------------------------------
# Pretraining: d24, width held at 768 (aspect-ratio 32) to isolate depth from d12/d14/d16/d20
$LAUNCH scripts.base_train $SEP \
    --depth=24 --aspect-ratio=32 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/exp1_mix50-25-25_moredata.json \
    --num-iterations=1600 --batch-size=1024 \
    --device-batch-size=8 \
    --model-tag=$TAG --run=$WANDB_RUN

fi

# -----------------------------------------------------------------------------
# SFT: identical recipe to the other depth experiments
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" \
    --device-batch-size=8 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json
