#!/bin/bash
# Build the pooled float16 cache (all subjects) and the GPT-2 word embeddings. CPU only, ~2-3 h.
#   mkdir -p logs && sbatch deep_decoding/slurm_cache.sh
#SBATCH --job-name=megmasc-deepcache
#SBATCH --partition=common
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

module purge
source /hpc/group/coganlab/akm87/miniconda3/conda/etc/profile.d/conda.sh
conda activate ieeg_share

DATA=${DATA:-$HOME/workspace/meg-masc-epochs}
CACHE=${CACHE:-$DATA/deep_cache}
export HF_HUB_OFFLINE=1   # GPT-2 is already in ~/.cache/huggingface; compute nodes may lack internet

cd "$SLURM_SUBMIT_DIR"
echo "on $(hostname), started $(date)"
python deep_decoding/build_cache.py --data-dir "$DATA" --cache "$CACHE" || exit 1
python deep_decoding/lm_embeddings.py --cache "$CACHE" || exit 1
echo "finished $(date)"
