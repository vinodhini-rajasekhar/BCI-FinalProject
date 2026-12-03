#!/bin/bash
# Download and epoch MEG-MASC on the Duke CS cluster, one subject per array task.
#
# Submit from the repository root (logs/ must exist first):
#   mkdir -p logs
#   sbatch --array=1 preprocessing/slurm_epoch.sh        # test: subject 01 only
#   sbatch preprocessing/slurm_epoch.sh                  # all 27 subjects
#
# Before the first run, set up the Python environment and download the shared
# metadata once (see preprocessing/README.md, "Running on the Duke CS cluster").
#
# Override paths with environment variables, e.g.
#   DATA=/usr/project/xtmp/$USER/meg-masc EXTRA="--dtype float16" sbatch preprocessing/slurm_epoch.sh

#SBATCH --job-name=megmasc-epoch
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=1-27%6
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail

DATA=${DATA:-/usr/project/xtmp/$USER/meg-masc}
VENV=${VENV:-$HOME/venvs/bci}
EXTRA=${EXTRA:-}
SUB=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")

source "$VENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"

echo "subject $SUB on $(hostname), data in $DATA, started $(date)"
python dataset/download.py --subjects "$SUB" --no-stimuli --out "$DATA"
# shellcheck disable=SC2086
python preprocessing/epoch_meg_masc.py --subjects "$SUB" --bids-root "$DATA" --skip-existing $EXTRA
echo "finished $(date)"
