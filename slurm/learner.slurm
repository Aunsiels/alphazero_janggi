#!/bin/bash
# The learner of a run, plus a self-play worker on the same GPU (training needs only a small part of it).
# Usage: sbatch --job-name=janggi-main-learner --gres=gpu:nvidia_h100_nvl:1 slurm/learner.slurm main [learner options]
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#SBATCH --time=96:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --partition=preemptable
#SBATCH --qos=preemptable
#SBATCH --account=pro_8605
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
RUN="runs/$1"; shift
echo "[$(date)] node=$SLURMD_NODENAME job=$SLURM_JOB_ID restart=${SLURM_RESTART_COUNT:-0}"
rm -f "$RUN/nets/DONE"  # when extending a finished run, or the workers would stop at once
uv run --no-sync python -m azero.selfplay --run "$RUN" --threads 8 &
uv run --no-sync python -m azero.train --run "$RUN" "$@" &
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
wait -n  # if either process fails, stop the job rather than leave the GPU idle
wait -n
echo "[$(date)] done"
