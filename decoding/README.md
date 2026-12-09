# MEG-MASC decoding results

Per-subject decoding results for all 27 MEG-MASC subjects: **phoneme identity** (39 classes), **phoneme
voicing** (voiced vs. unvoiced) and **word meaning** (word2vec embeddings). Every decoder has scores per
fold, a 100-permutation test, per-trial predictions and a time-resolved version. The same repository also has
the results of two **deep decoders** (EEGNet and a CNN–transformer) trained on all subjects pooled, in `deep/`:
see [Deep decoders](#deep-decoders).

- Input data: the epoched MEG in [neelnair6/meg-masc-epochs](https://huggingface.co/datasets/neelnair6/meg-masc-epochs)
  (208 sensors, 100 Hz, −0.5 to 1.0 s around each phoneme or word onset).
- Results: [aretim/meg-masc-decoding-results](https://huggingface.co/datasets/aretim/meg-masc-decoding-results)
  on Hugging Face: about 220 MB of linear results (12 files per subject) and about 490 MB of deep results in `deep/`.
- Code: [`decode_subjects.py`](decode_subjects.py), the script version of [`playground.ipynb`](playground.ipynb), and
  [`../deep_decoding/`](../deep_decoding) for the deep decoders. See [Rerunning](#rerunning) below.
- Figures for the write-up: [`plot_results.py`](plot_results.py) writes them to [`figures/`](figures).

## Download

```bash
pip install -U huggingface_hub

# everything
hf download aretim/meg-masc-decoding-results --repo-type dataset --local-dir ./decoding_results

# one subject only
hf download aretim/meg-masc-decoding-results --repo-type dataset --include "sub-01/*" --local-dir ./decoding_results

# only the summaries and time courses (skips the large prediction CSVs)
hf download aretim/meg-masc-decoding-results --repo-type dataset \
    --include "*/summary.json" --include "*/timeresolved_*.csv" --local-dir ./decoding_results

# deep decoders: everything, or only scores and predictions (skips the model weights)
hf download aretim/meg-masc-decoding-results --repo-type dataset --include "deep/*" --local-dir ./decoding_results
hf download aretim/meg-masc-decoding-results --repo-type dataset --include "deep/*" --exclude "*.pt" --local-dir ./decoding_results
```

The same downloads from Python:

```python
from huggingface_hub import snapshot_download

path = snapshot_download("aretim/meg-masc-decoding-results", repo_type="dataset",
                         allow_patterns=["sub-01/*"], local_dir="decoding_results")
```

## What was decoded

| Decoder | Epochs | Target | Features | Model | Score | Chance |
|---|---|---|---|---|---|---|
| `phoneme` | phoneme onsets | `phoneme` (39 classes) | 0–0.5 s, 50 ms bins × 208 sensors = 2080 | StandardScaler + LDA (`solver='lsqr'`, `shrinkage='auto'`) | balanced accuracy | 1/39 = 0.026 |
| `voicing` | phoneme onsets | `voiced` (0/1) | same | same | balanced accuracy | 0.5 |
| `semantic` | word onsets | 300-d word2vec vector of `word_lower` | 0–1.0 s, 50 ms bins × 208 sensors = 4160 | StandardScaler + RidgeCV (α ∈ 10², 10^2.5, …, 10⁶) | balanced top-10 accuracy over the 250 most frequent words | ~0.050 (see notes) |

The same procedure was used for every decoder:

- **Cross-validation.** 4-fold `GroupKFold` grouped by story (`task` 0–3), so each fold tests on one story the model
  never saw. Both sessions of a story stay on the same side. Subjects 03, 12, 16, 20 and 21 have one session
  (4 recordings), and the others have two (8 recordings).
- **Semantic scoring.** The predicted vector is compared, by cosine similarity, with the vectors of the 250 most
  frequent words (`vocab.csv`). A test trial is a hit if its true word is among the 10 most similar. Hit rates are
  averaged per word, then across words. Only test trials whose word is in the 250 are scored, but training uses
  every word with a word2vec vector.
- **Permutation test.** Labels (phoneme, voicing) or embedding rows (semantic) are shuffled across all trials, and
  the same 4-fold CV is rerun 100 times (seed 0). The p-value is `(#{null mean ≥ observed mean} + 1) / 101`, so
  the smallest possible p is 0.0099.
- **Time-resolved.** The same model and folds, using the 208 sensors averaged over a 50 ms window that slides in
  10 ms steps across the whole epoch (147 windows). There is no permutation test for these.

## Results at a glance

Mean over the 27 subjects (from each subject's `summary.json`):

| Decoder | Mean score (range) | Mean of the null | Subjects with p < 0.05 |
|---|---|---|---|
| phoneme | 0.033 (0.029–0.042) | 0.026 | 27 / 27 |
| voicing | 0.513 (0.504–0.542) | 0.500 | 27 / 27 |
| semantic | 0.0505 (0.049–0.053) | 0.050 | 7 / 27 |

## Files

```
sub-XX/
  summary.json                  scores, chance, p-value and null distribution for each decoder
  settings.json                 everything needed to reproduce the run
  vocab.csv                     the 250 words used for semantic scoring
  predictions_phoneme.csv       one row per phoneme trial
  predictions_voicing.csv       one row per phoneme trial
  predictions_semantic.csv      one row per scored word trial
  null_phoneme.npy              permutation scores, (100 permutations, 4 folds)
  null_voicing.npy
  null_semantic.npy
  timeresolved_phoneme.csv      score over time, one row per 50 ms window
  timeresolved_voicing.csv
  timeresolved_semantic.csv
```

### `summary.json`

One block for each of `phoneme`, `voicing` and `semantic`:

| Key | Meaning |
|---|---|
| `fold_scores` | score on each of the 4 folds (fold k tests story `settings.json → fold_test_tasks[k]`) |
| `mean`, `std` | over the 4 folds |
| `chance` | nominal chance: 1/39, 0.5, or 10/250 |
| `p_value`, `n_perm` | permutation test (100 permutations) |
| `null_distribution` | 100 values, each the mean over folds of one permutation (= `null_*.npy` averaged over axis 1) |
| `null_mean`, `null_std` | mean and SD of `null_distribution` |
| `n_trials` | trials scored (for semantic, the test trials whose word is in the 250) |
| `classes`, `n_classes` | phoneme and voicing only |
| `ridge_alpha_per_fold` | semantic only: the α RidgeCV chose on each fold |

### `predictions_phoneme.csv`, `predictions_voicing.csv`

Out-of-fold predictions, one row for every phoneme trial of the subject.

| Column | Meaning |
|---|---|
| `trial_index` | row in the subject's phoneme trials, concatenated in sorted file order (`ses-0_task-0`, `ses-0_task-1`, …, `ses-1_task-3`) |
| `fold` | the fold in which this trial was tested (0–3) |
| `true`, `pred`, `correct` | true label, predicted label, whether they match (phoneme symbol, or 0/1 for voicing) |
| `story`, `session`, `task`, `onset` | which recording, and onset time in s from the start of that recording |
| `recording_trial` | row within that recording's `_phonemes_X.npy` / `_phonemes_labels.tsv` in the epochs dataset |
| `phoneme`, `word`, `position` | the phoneme, the word it belongs to, and its position in the word |

### `predictions_semantic.csv`

One row for each word trial that was scored, that is, each word with a word2vec vector that is among the 250 in
`vocab.csv`.

| Column | Meaning |
|---|---|
| `trial_index` | row in the subject's word trials, concatenated in sorted file order (all words, including those without a vector) |
| `fold` | the fold in which this trial was tested |
| `true` | the true word (lowercase) |
| `hit_top10` | whether `true` is among `top1`–`top10` |
| `rank_true` | rank of the true word among the 250 (1 = most similar) |
| `cos_true` | cosine similarity between the predicted vector and the true word's vector |
| `top1` … `top10`, `top10` | the 10 closest vocabulary words, in order, and the same list joined with `;` |
| `story`, `session`, `task`, `onset`, `recording_trial` | as above, for `_words_X.npy` / `_words_labels.tsv` |
| `word` | the word as written in the transcript (original case) |

### `timeresolved_*.csv`

One row per 50 ms window: `t_start`, `t_end`, `time` (window center, s, relative to onset), `fold_0`…`fold_3`,
`mean`, `std` and `chance`. The semantic file also has `alpha_fold_0`…`alpha_fold_3`. Every subject's file has
the same 147 time points, so the files can be stacked across subjects.

### `null_*.npy`

Shape `(100, 4)`: permutation × fold, with the same fold order as `fold_scores`.

### `settings.json`, `vocab.csv`

`settings.json` lists the recordings used, trial counts, windows and bins (in seconds and samples), the classifier,
the regressor and α grid, CV and permutation settings, which story each fold tested, the 250-word vocabulary, and
package versions. `vocab.csv` has `rank`, `word` and `count`, where `count` is the number of trials of that word
for this subject. The vocabulary is chosen per subject, so it can differ slightly between subjects.

## How the files connect

- **Back to the MEG data.** Each prediction row points to its epoch in
  [neelnair6/meg-masc-epochs](https://huggingface.co/datasets/neelnair6/meg-masc-epochs):
  `sub-XX/sub-XX_ses-{session}_task-{task}_{phonemes|words}_X.npy[recording_trial]`, with labels in the matching
  `_labels.tsv` row. `trial_index` is the same trial's index after concatenating all of the subject's recordings
  in sorted file order.
- **Within a subject.** `predictions_phoneme.csv` and `predictions_voicing.csv` have the same rows in the same
  order, and `fold` matches the folds in `summary.json`, the `null_*.npy` columns, and the `fold_k` columns of the
  time-resolved files.
- **Across subjects.** Folds are defined by story, so fold k tests the same story (`fold_test_tasks` in
  `settings.json`) in every subject.

## Loading examples

```python
import json, glob
import numpy as np
import pandas as pd

root = "decoding_results"

# scores and p-values for every subject
rows = []
for f in sorted(glob.glob(f"{root}/sub-*/summary.json")):
    s = json.load(open(f))
    for dec in ("phoneme", "voicing", "semantic"):
        rows.append({"subject": s["subject"], "decoder": dec, "score": s[dec]["mean"],
                     "null_mean": s[dec]["null_mean"], "p": s[dec]["p_value"]})
summary = pd.DataFrame(rows)

# group time course: subjects × time
tr = [pd.read_csv(f) for f in sorted(glob.glob(f"{root}/sub-*/timeresolved_phoneme.csv"))]
times = tr[0]["time"].to_numpy()
scores = np.stack([d["mean"].to_numpy() for d in tr])   # (27, 147)

# phoneme confusion matrix for one subject
p = pd.read_csv(f"{root}/sub-01/predictions_phoneme.csv")
confusion = pd.crosstab(p["true"], p["pred"], normalize="index")
```

## Notes and caveats

- **Time-resolved voicing is not informative.** Voicing is imbalanced (about 76% voiced), and LDA uses class
  frequencies as priors. With the 208 sensors of a single window, it predicts "voiced" for almost every trial,
  so balanced accuracy is 0.500 at every time point for every subject. The 0–0.5 s voicing decoder
  (`summary.json`, `predictions_voicing.csv`) is not affected in the same way. It is above chance in all subjects,
  though it still predicts "voiced" for most trials.
- **Semantic chance is about 0.050, not 0.04.** The `chance` field (10/250 = 0.04) is a nominal value. The
  permutation nulls average 0.050 in every subject, and the pre-onset time-resolved scores sit at the same level.
  Compare semantic scores with `null_mean` or the null distribution, not with `chance`. At that level, the
  semantic decoder is not clearly above chance overall (7 of 27 subjects with p < 0.05).
- **RidgeCV chose α = 10⁶, the top of the grid,** on every fold of the 0–1.0 s semantic decoder, and in
  87% of the time-resolved window × fold fits. The best regularization may lie beyond the grid that was searched.
- **Phoneme time courses are small.** Averaged over subjects, the time-resolved phoneme score peaks at about
  0.028 at 0.13 s, against a chance level of 0.026.
- p-values come from 100 permutations, so 0.0099 is the floor. Many subjects reach it.
- No correction for multiple comparisons has been applied, across subjects or across time points.

## Deep decoders

Two deep models per task, trained on all 27 subjects pooled (code and method in [`../deep_decoding/`](../deep_decoding)).
They use the same trials, post-onset windows, folds (fold k tests the same story) and scoring as the linear decoders
above, so the two can be compared trial by trial.

| Run (`deep/<run>/`) | Model | Target |
|---|---|---|
| `phoneme_eegnet`, `phoneme_cnntransformer` | EEGNet, CNN–transformer | phoneme (39 classes) |
| `voicing_eegnet`, `voicing_cnntransformer` | same | voiced (0/1) |
| `semantic_eegnet_w2v`, `semantic_cnntransformer_w2v` | same | word2vec, as the ridge decoder |
| `semantic_eegnet_lm`, `semantic_cnntransformer_lm` | same | GPT-2 layer-8 contextual embedding |

Mean over the 27 subjects (each subject averaged over the 4 folds), with the linear decoder for comparison:

| Task | Linear | EEGNet | CNN–transformer | Chance |
|---|---|---|---|---|
| phoneme | 0.0333 | 0.0393 | 0.0368 | 0.026 |
| voicing | 0.513 | 0.559 | 0.526 | 0.5 |
| semantic, word2vec | 0.0505 | 0.0642 | 0.0661 | ~0.050 (permutation null) |
| semantic, GPT-2 | – | 0.0635 | 0.0601 | ~0.050 |

Every deep decoder beats the linear one (paired Wilcoxon over subjects, p < 10⁻⁶). The deep decoders have no
permutation test, so compare them with the linear decoders' `null_mean` (see [Notes](#notes-and-caveats-1) below).

### Files

```
deep/
  comparison/
    per_subject.csv       subject, task, model, score (mean over 4 folds), n_folds; linear rows included (LDA, ridge)
    summary.csv           one row per task x model: means, SEM, deep - linear, Wilcoxon p-values
  <run>/fold_<k>/
    scores.csv            one row per subject: subject, fold, test_task, score, chance (nominal), n_trials
    predictions.csv.gz    one row per test trial of every subject (the held-out story)
    history.csv           per epoch: train_loss, val_score, lr, seconds
    config.json           settings, sizes, best epoch, GPU, timing
    model.pt              PyTorch state dict of the best epoch (by validation score)
```

`predictions.csv.gz` has the same columns as the linear prediction files, plus `subject`:

- phoneme, voicing: `subject`, `trial_index`, `fold`, `true`, `pred`, `correct`, `story`, `session`, `task`, `onset`,
  `recording_trial`.
- semantic: `subject`, `trial_index`, `fold`, `true`, `hit_top10`, `rank_true`, `cos_true`, `top10` (the 10 closest
  words joined with `;`), `story`, `session`, `task`, `onset`, `recording_trial`. The candidate words are the
  subject's 250 in `sub-XX/vocab.csv`.

### Joining deep and linear predictions

`trial_index` is the same trial in both (checked: every trial matches, with identical true label, onset and fold).
Join a subject's deep rows to its linear file on `trial_index`, which also brings in `phoneme`, `word` and
`position`, which the deep files lack:

```python
import pandas as pd

root = "decoding_results"
deep = pd.concat(pd.read_csv(f"{root}/deep/phoneme_eegnet/fold_{k}/predictions.csv.gz") for k in range(4))
deep = deep[deep["subject"] == "sub-01"]
lin = pd.read_csv(f"{root}/sub-01/predictions_phoneme.csv")
both = lin.merge(deep[["trial_index", "pred", "correct"]], on="trial_index", suffixes=("_linear", "_deep"))
```

### Notes and caveats

- **No permutation test.** One would need 100 retrainings. Compare with the linear decoders' permutation null instead.
- **No time-resolved version.** Each deep model was trained on the whole post-onset window (0–0.5 s for phonemes,
  0–1.0 s for words).
- **Pooled training.** The deep models differ from the linear ones both in architecture and in training on all
  subjects rather than one, so a difference between them cannot be put down to either alone.
- **Semantic `chance` in `scores.csv` is nominal** (10/250). As for the linear decoder, the empirical chance depends
  on the held-out story (0.040–0.061); compare with the linear `null_mean`, story by story.
- **Class weights.** Phoneme decoders use inverse square-root class weights (capped at 10× the mean), voicing uses
  inverse class weights.
- **Single run.** One random seed and fixed hyperparameters per model.

## Rerunning

You only need this to change the analysis. The results above were produced with the defaults.

```bash
python decoding/decode_subjects.py --subjects 01 --n-jobs 8     # one subject, from the repository root
mkdir -p logs && sbatch decoding/slurm_decode.sh                # all 27 subjects, one SLURM array task each
```

The script expects the epochs dataset in `~/workspace/meg-masc-epochs` (change it with `--data-dir`) and writes to
`<data-dir>/decoding_results/` (change it with `--out`). The semantic decoder needs the gensim model
`word2vec-google-news-300` (about 1.6 GB, downloaded to `~/gensim-data` on first use, so download it on a node with
internet access before submitting jobs). [`slurm_decode.sh`](slurm_decode.sh) activates a specific conda env: edit
the `source .../conda.sh` and `conda activate` lines for your own setup.

Options: `--n-perm` (default 100), `--decoders phoneme voicing semantic`, `--tr-step` (time-resolved step in
samples, default 1 = 10 ms), `--no-timeresolved`, `--skip-existing`, `--seed`. With 100 permutations on 16 CPUs, one
subject took 1–3.5 hours and peaked at about 70 GB of memory (about 40 GB for one-session subjects).

## Citation

The underlying data is MEG-MASC: Gwilliams, L., Flick, G., Marantz, A., Pylkkänen, L., Poeppel, D. & King, J.-R.
(2023). *Introducing MEG-MASC: a high-quality magneto-encephalography dataset for evaluating natural speech
processing.* Scientific Data 10, 862. [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5)

## AI use

The decoding script (`decode_subjects.py`, `slurm_decode.sh`) and this README were written with the help of Claude
(Anthropic), an AI assistant, based on the methods in `playground.ipynb`. Chat history: [ai-use-transcript.txt](ai-use-transcript.txt)
