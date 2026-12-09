#!/bin/bash
# CPU version of slurm_train.sh, for EEGNet (small enough to train on CPU: ~5-15 h per fold).
# The CNN-transformer is ~10x slower per trial and should use slurm_train.sh (GPU).
#   sbatch --export=ALL,TASK=phoneme,MODEL=eegnet deep_decoding/slurm_train_cpu.sh
#SBATCH --job-name=megmasc-deep-cpu
#SBATCH --partition=common
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out

module purge
source /hpc/group/coganlab/akm87/miniconda3/conda/etc/profile.d/conda.sh
conda activate ieeg_share

DATA=${DATA:-$HOME/workspace/meg-masc-epochs}
EMB=${EMB:-w2v}
EXTRA=${EXTRA:-}
# keep PyTorch to the allocated cores (it otherwise starts one thread per core of the node)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

cd "$SLURM_SUBMIT_DIR"
echo "$TASK $MODEL $EMB fold $SLURM_ARRAY_TASK_ID on $(hostname) (CPU, $SLURM_CPUS_PER_TASK cores), started $(date)"
# shellcheck disable=SC2086
python deep_decoding/train.py --task "$TASK" --model "$MODEL" --embedding "$EMB" --device cpu \
    --fold "$SLURM_ARRAY_TASK_ID" --cache "$DATA/deep_cache" --baseline "$DATA/decoding_results" \
    --out "$DATA/deep_results" $EXTRA
echo "finished $(date)"
