#!/bin/bash
# =============================================================================
# SFT-only run, on top of our already-pretrained, corrected-filter d14@80% base
# checkpoint (d14_filtered_v2, score 14.14 with the baseline SFT mixture).
# Applies Botond's winning SFT mixture (his executive summary, section 3):
# more TinyGSM (100K instead of 21K), less SmolTalk (0.1 instead of 1), which
# took his unfiltered d14@80% from 13.81 to 18.82. Tests whether the filtered-
# data gain stacks with his SFT recipe.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
WANDB_RUN="${WANDB_RUN:-dummy}"
BASE_TAG="${BASE_TAG:-d14_filtered_v2}"       # our already-pretrained base checkpoint; not rebuilt here
SFT_TAG="${SFT_TAG:-d14_filtered_sft_v2}"
mkdir -p "$NANOCHAT_BASE_DIR"

command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

# -----------------------------------------------------------------------------
# SFT sources: tinygsm's max_docs raised to 100K in configs/data/exp_filtered.json
# (was 21K). That config change alone gives tinygsm a new cache fingerprint, so
# this rebuilds only tinygsm; gsm8k/mbpp/smoltalk and the pretrain sources are
# unchanged and already cached.
python -m scripts.prepare_data --config configs/data/exp_filtered.json

# -----------------------------------------------------------------------------
# SFT: Botond's winning mixture, applied to our filtered-data base
python -m scripts.chat_sft \
    --source=base --model-tag=$BASE_TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.1" \
    --device-batch-size=8 \
    --val-every=0 --save-every=25 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
python -m scripts.evaluate --model sft:$SFT_TAG --output results/${SFT_TAG}.json
