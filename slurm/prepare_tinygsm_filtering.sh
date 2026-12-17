#!/bin/bash
#SBATCH --job-name=tinygsm_prep
#SBATCH --account=cs-433
#SBATCH --partition=mig24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --output=logs/tinygsm_prep_%j.out

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/aboujaou/nanochat

python -u -m scripts.prepare_data \
    --config configs/data/tinygsm_filtering.json \
    --num-workers 4 \
    2>&1 | tee logs/prepare_tinygsm_filtering.log
