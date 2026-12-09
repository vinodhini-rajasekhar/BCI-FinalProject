#!/bin/bash
# Submit the deep runs (each run = 4 fold jobs), from the repository root.
#   bash deep_decoding/submit_all.sh                          # all 8 runs on GPU
#   bash deep_decoding/submit_all.sh "" cnntransformer        # only CNN-transformer runs
#   bash deep_decoding/submit_all.sh semantic                 # only semantic runs
#   CPU=1 bash deep_decoding/submit_all.sh "" eegnet          # EEGNet runs on CPU (slurm_train_cpu.sh)
mkdir -p logs
TASK_FILTER=${1:-}
MODEL_FILTER=${2:-}
SCRIPT=deep_decoding/slurm_train.sh
[[ -n "${CPU:-}" ]] && SCRIPT=deep_decoding/slurm_train_cpu.sh
while read -r TASK MODEL EMB; do
    [[ -n "$TASK_FILTER" && "$TASK" != "$TASK_FILTER" ]] && continue
    [[ -n "$MODEL_FILTER" && "$MODEL" != "$MODEL_FILTER" ]] && continue
    echo "submitting $TASK $MODEL $EMB ($SCRIPT)"
    sbatch --job-name="deep-$TASK-$MODEL-$EMB" --export=ALL,TASK="$TASK",MODEL="$MODEL",EMB="$EMB" "$SCRIPT"
done <<'EOF'
phoneme eegnet w2v
phoneme cnntransformer w2v
voicing eegnet w2v
voicing cnntransformer w2v
semantic eegnet w2v
semantic cnntransformer w2v
semantic eegnet lm
semantic cnntransformer lm
EOF
