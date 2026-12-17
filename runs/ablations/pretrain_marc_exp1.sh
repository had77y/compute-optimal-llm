#!/bin/bash
#SBATCH --job-name=marc_d14
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=logs/pretrain_%j.out
#SBATCH --error=logs/pretrain_%j.err

set -euo pipefail

cd ~/compute-optimal-llm
source .venv/bin/activate

export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
export OMP_NUM_THREADS=1

echo "Training started at: $(date)"
echo "Storage: $NANOCHAT_BASE_DIR"

nvidia-smi

python -u -m scripts.base_train \
    --depth 14 \
    --max-seq-len 1024 \
    --window-pattern L \
    --mixture configs/mixtures/experiment1.json \
    --num-iterations 2956 \
    --batch-size 512 \
    --device-batch-size 8 \
    --model-tag d14_marc_exp1 \
    --save-every 250 \
    --eval-every 250 \
    --run dummy

echo "Training finished at: $(date)"
