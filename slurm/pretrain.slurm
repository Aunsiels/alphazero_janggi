#!/bin/bash
# Supervised network from the human games: runs/human/net.pt, used by the learner with --init.
# Usage: sbatch --job-name=janggi-pretrain --gres=gpu:nvidia_l4:1 slurm/pretrain.slurm [--blocks 10 --channels 128]
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
set -euo pipefail
echo "[$(date)] node=$SLURMD_NODENAME job=$SLURM_JOB_ID"
uv run --no-sync python -m azero.pretrain "$@"
echo "[$(date)] done"
