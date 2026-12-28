#!/bin/bash
# Extra self-play workers. Any number, on any GPU, started or killed at any time.
# Usage: sbatch --job-name=janggi-main-play --gres=gpu:nvidia_l4:1 --array=1-4 slurm/selfplay.slurm main [options]
#SBATCH --output=outputs/slurm/%x_%A_%a.out
#SBATCH --error=outputs/slurm/%x_%A_%a.err
#SBATCH --time=96:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --partition=preemptable
#SBATCH --qos=preemptable
#SBATCH --account=pro_8605
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
RUN="runs/$1"; shift
echo "[$(date)] node=$SLURMD_NODENAME job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0}"
exec uv run --no-sync python -m azero.selfplay --run "$RUN" "$@"
