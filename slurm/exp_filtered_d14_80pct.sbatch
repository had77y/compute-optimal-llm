#!/bin/bash
#SBATCH --job-name=exp_filtered_d14_80pct
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=14:00:00
#SBATCH --output=logs/%x_%j.out
cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
TAG=d14_filtered bash runs/ablations/exp_filtered_d14_80pct.sh
