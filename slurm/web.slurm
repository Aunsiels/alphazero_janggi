#!/bin/bash
# Play against a network in the browser. The log gives the two steps to follow; scancel the job when you are done.
# Usage: sbatch --job-name=janggi-web --gres=gpu:nvidia_l4:1 slurm/web.slurm runs/big/nets/A.pt
#SBATCH --output=outputs/slurm/%x_%j.out
#SBATCH --error=outputs/slurm/%x_%j.err
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --partition=preemptable
#SBATCH --qos=preemptable
#SBATCH --account=pro_8605
set -euo pipefail
uv run --no-sync python -m azero.web "$@" --host 0.0.0.0
