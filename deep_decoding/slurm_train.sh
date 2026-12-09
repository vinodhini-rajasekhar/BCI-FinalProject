#!/bin/bash
# Train one deep decoder; the array index is the story fold (0-3).
#   sbatch --export=ALL,TASK=phoneme,MODEL=eegnet deep_decoding/slurm_train.sh
#   sbatch --export=ALL,TASK=semantic,MODEL=cnntransformer,EMB=lm deep_decoding/slurm_train.sh
#   EXTRA="--epochs 5" passes extra arguments to train.py.
#SBATCH --job-name=megmasc-deep
# gpu-common or the lab node (coganlab-gpu), whichever has a free GPU first
#SBATCH --partition=gpu-common,coganlab-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out

module purge
source /hpc/group/coganlab/akm87/miniconda3/conda/etc/profile.d/conda.sh
conda activate ieeg_share

DATA=${DATA:-$HOME/workspace/meg-masc-epochs}
EMB=${EMB:-w2v}
EXTRA=${EXTRA:-}

cd "$SLURM_SUBMIT_DIR"
echo "$TASK $MODEL $EMB fold $SLURM_ARRAY_TASK_ID on $(hostname) ($(nvidia-smi -L | head -1)), started $(date)"
# shellcheck disable=SC2086
python deep_decoding/train.py --task "$TASK" --model "$MODEL" --embedding "$EMB" \
    --fold "$SLURM_ARRAY_TASK_ID" --cache "$DATA/deep_cache" --baseline "$DATA/decoding_results" \
    --out "$DATA/deep_results" $EXTRA
echo "finished $(date)"
