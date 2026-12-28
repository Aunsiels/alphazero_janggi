#!/bin/bash
# Matches against Fairy-Stockfish at several strengths. Run slurm/setup_fish.sh first. Resumable, match by match.
# Usage: sbatch --job-name=janggi-fish --gres=gpu:nvidia_l4:1 slurm/fish.slurm runs/main/nets/A.pt [options]
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=preemptable
#SBATCH --qos=preemptable
#SBATCH --account=pro_8605
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
uv run --no-sync python -m azero.fish "$@"
