#!/bin/bash
# Submit with:  sbatch --job-name=<name> scripts/job.sh scripts/<your_script>.py configs/<x>.yaml
# The log is written to logs/<YYYY-MM-DD>/<job-name>_<job-id>.out (folder per day, ignored by git).
# Adjust partition / resources to your cluster.
#SBATCH --job-name=hfpef
#SBATCH --output=/dev/null
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
##SBATCH --partition=gpu
##SBATCH --gres=gpu:1

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# SLURM cannot put the date into --output, so the log is redirected here instead.
LOG_DIR="logs/$(date +%F)"
mkdir -p "$LOG_DIR"
exec > "$LOG_DIR/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out" 2>&1

SCRIPT=$1
CONFIG=${2:-configs/default.yaml}
echo "job ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) on $(hostname), started $(date '+%F %T')"
echo "script: $SCRIPT  config: $CONFIG"
uv run python "$SCRIPT" --config "$CONFIG"
echo "finished $(date '+%F %T')"
