#!/bin/bash
# Upload the epoched MEG-MASC output to a public Hugging Face dataset repository.
#
# One-time setup (on the login node):
#   ~/venvs/bci/bin/pip install 'huggingface_hub>=2.5,<3'
#   ~/venvs/bci/bin/hf auth login            # paste a token with WRITE access
#
# Submit from the repository root, with your Hugging Face username:
#   REPO=your-username/meg-masc-epochs sbatch preprocessing/slurm_upload_hf.sh
#
# The upload is split into several commits and resumes where it stopped if the job is
# interrupted: just submit it again.

#SBATCH --job-name=hf-upload
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

: "${REPO:?set REPO=your-username/meg-masc-epochs when submitting}"
EPOCHS=${EPOCHS:-/usr/project/xtmp/$USER/meg-masc/derivatives/epochs}
VENV=${VENV:-$HOME/venvs/bci}

source "$VENV/bin/activate"
cd "$SLURM_SUBMIT_DIR"

# The dataset card becomes the repository's front page.
cp preprocessing/hf_dataset_card.md "$EPOCHS/README.md"

echo "uploading $EPOCHS to $REPO (public dataset), started $(date)"
hf upload "$REPO" "$EPOCHS" . --repo-type dataset --no-private \
    --exclude ".cache/*" --commit-message "Add MEG-MASC epochs"
echo "finished $(date)"
