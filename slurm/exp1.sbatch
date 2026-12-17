#!/bin/bash
#SBATCH --job-name=exp1
#SBATCH --partition=mig24gb
#SBATCH --qos=academic
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
cd ~/compute-optimal-llm
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
TAG=d12_experiment1_mix bash runs/ablations/experiment1_mix.sh