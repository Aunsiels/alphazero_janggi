#!/bin/bash
# Elo curve of a run so far. Resumable: rerun it whenever you want to extend the curve.
# Usage: sbatch --job-name=janggi-main-ladder --gres=gpu:nvidia_l4:1 slurm/ladder.slurm main [arena options]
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
RUN="$1"; shift
uv run --no-sync python -m azero.arena --ladder "runs/$RUN" "$@"
