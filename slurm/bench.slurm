#!/bin/bash
# Speed of every stage on one GPU, and the resulting estimate of the training time (~5 min).
# Usage: sbatch --job-name=janggi-bench-h100 --gres=gpu:nvidia_h100_nvl:1 slurm/bench.slurm [bench options]
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#SBATCH --time=0:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
lscpu | grep "Model name"
uv run --no-sync python -m azero.bench --json "outputs/bench_${SLURM_JOB_ID}.json" "$@"
