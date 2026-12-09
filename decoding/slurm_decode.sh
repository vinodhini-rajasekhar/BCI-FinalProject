#!/bin/bash
#SBATCH --job-name=megmasc-decode
#SBATCH --partition=common
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --array=1-27%8
#SBATCH --output=logs/%x_%A_%a.out

module purge
source /hpc/group/coganlab/akm87/miniconda3/conda/etc/profile.d/conda.sh
conda activate ieeg_share


DATA=${DATA:-$HOME/workspace/meg-masc-epochs}
EXTRA=${EXTRA:-}
SUB=$(printf "%02d" "$SLURM_ARRAY_TASK_ID")


cd "$SLURM_SUBMIT_DIR"
echo "subject $SUB on $(hostname), started $(date)"
# shellcheck disable=SC2086
python decoding/decode_subjects.py --data-dir "$DATA" --subjects "$SUB" \
    --n-jobs "$SLURM_CPUS_PER_TASK" --skip-existing $EXTRA
echo "finished $(date)"
