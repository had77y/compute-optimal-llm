#!/bin/bash
# =============================================================================
# RL stage (course's fixed pipeline, nanochat/rl.py, DO NOT MODIFY) on top of
# our filtered-data d14@80% base, after SFT with Botond's winning mixture (see
# exp_filtered_d14_sft_v2.sh). Dose from his report (section 4): 1e7 math +
# 1e7 code tokens, ~1% of budget, the best dose he measured (more over-
# specializes and collapses).
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
WANDB_RUN="${WANDB_RUN:-dummy}"
SFT_TAG="${SFT_TAG:-d14_filtered_sft_v2}"
RL_TAG="${RL_TAG:-${SFT_TAG}_rl}"
mkdir -p "$NANOCHAT_BASE_DIR"

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

# -----------------------------------------------------------------------------
# RL problems are fixed (GSM8K math, TinyGSM+MBPP code) and independent of our
# data config; build them once with --rl.
python -m scripts.prepare_data --rl

# -----------------------------------------------------------------------------
# RL: fixed pipeline, only --math-tokens/--code-tokens are ours to choose
python -m scripts.chat_rl \
    --source=sft --model-tag=$SFT_TAG --output-tag=$RL_TAG \
    --math-tokens=1e7 --code-tokens=1e7 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
python -m scripts.evaluate --model rl:$RL_TAG --output results/${RL_TAG}.json
