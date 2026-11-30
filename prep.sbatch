#!/bin/bash
#SBATCH --job-name=prep
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --gpus=1
cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
python -m scripts.prepare_data --config configs/data/experiment1_mix.json
python -m scripts.tok_train