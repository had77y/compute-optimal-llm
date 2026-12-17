#!/bin/bash
#SBATCH --job-name=exp_filtered_d14_95pct
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
TAG=d14_filtered_95pct bash runs/ablations/exp_filtered_d14_95pct.sh
