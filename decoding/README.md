# Decoding

[`decode_subjects.py`](decode_subjects.py) is the script version of [`playground.ipynb`](playground.ipynb).
It runs phoneme, voicing and semantic decoding for every subject in `~/workspace/meg-masc-epochs`
(format: [`preprocessing/README.md`](../preprocessing/README.md)).

| Decoder | Epochs | Features | Model | Score (chance) |
|---|---|---|---|---|
| phoneme | phoneme onsets | 0–0.5 s, 50 ms bins × 208 sensors (2080) | StandardScaler + shrinkage LDA (`lsqr`, `auto`) | balanced accuracy (1/39) |
| voicing | phoneme onsets | same | same, on `voiced` (0/1) | balanced accuracy (0.5) |
| semantic | word onsets | 0–1.0 s, 50 ms bins × 208 sensors (4160) | StandardScaler + RidgeCV (α in 10²–10⁶) → word2vec (300-d) | balanced top-10 accuracy over the 250 most frequent words (10/250) |

All decoders use the subject's recordings (8, or 4 for one-session subjects), with 4-fold GroupKFold grouped by
story (`task`), so both sessions of a story are on the same side. Each decoder gets a permutation test
(labels or embedding rows shuffled, cross-validation rerun; p = (#{null ≥ observed} + 1) / (n_perm + 1))
and a time-resolved version: the same model on the 208 sensors averaged over a sliding 50 ms window
(step 10 ms, across −0.5–1.0 s). The time-resolved version has no permutation test.

## Run

```bash
python decoding/decode_subjects.py --subjects 01 --n-jobs 8     # one subject
mkdir -p logs && sbatch decoding/slurm_decode.sh                # all subjects, one SLURM task each
```

Options: `--n-perm` (default 100), `--decoders phoneme voicing semantic`, `--tr-step` (samples),
`--no-timeresolved`, `--skip-existing`, `--seed`, `--out`.

## Outputs: `~/workspace/meg-masc-epochs/decoding_results/sub-XX/`

| File | Contents |
|---|---|
| `summary.json` | per decoder: `fold_scores`, `mean`, `std`, `chance`, `p_value`, `n_perm`, `null_distribution` (mean over folds per permutation), `n_trials`; RidgeCV α per fold for semantic |
| `null_{phoneme,voicing,semantic}.npy` | null scores, shape (n_perm, 4 folds) |
| `predictions_{phoneme,voicing}.csv` | one row per trial: `trial_index`, `fold`, `true`, `pred`, `correct`, `story`, `session`, `task`, `onset`, `recording_trial`, `phoneme`, `word`, `position` |
| `predictions_semantic.csv` | one row per test trial in the vocabulary: `trial_index`, `fold`, `true`, `hit_top10`, `rank_true` (rank of the true word among the 250), `cos_true`, `top1`…`top10`, `top10` (`;`-joined), `story`, `session`, `task`, `onset`, `recording_trial`, `word` |
| `timeresolved_{phoneme,voicing,semantic}.csv` | one row per window: `t_start`, `t_end`, `time` (center, s), `fold_0`…`fold_3`, `mean`, `std`, `chance` (+ `alpha_fold_k` for semantic) |
| `vocab.csv` | the 250 words: `rank`, `word`, `count` |
| `settings.json` | windows, bins, classifiers, α grid and chosen α, CV, permutation settings, files used, trial counts, vocabulary, package versions |

`trial_index` is the row in the subject's recordings concatenated in sorted file order (as in the notebook);
`recording_trial` is the row within that recording's `_X.npy` / `_labels.tsv`.
