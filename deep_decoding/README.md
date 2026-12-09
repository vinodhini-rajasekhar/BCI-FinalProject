# Deep decoders vs. linear baselines (MEG-MASC)

Tests whether learned features beat the per-subject linear baselines in [`../decoding`](../decoding) (LDA for
phoneme and voicing, ridge for word meaning). Two deep models are trained on data **pooled across all 27 subjects**,
each with a subject-specific input layer:

| Model | Architecture | Loss |
|---|---|---|
| `eegnet` | EEGNet (Lawhern et al., 2018): temporal conv, depthwise spatial conv, separable conv (F1=16, D=4, F2=64) | phoneme, voicing: class-weighted cross-entropy; semantic: CLIP-style contrastive |
| `cnntransformer` | d'Ascoli et al. (2024)-style: residual dilated conv blocks (Défossez et al., 2023), then a 4-layer transformer over time, read out from a [CLS] token | same |

Both start with a learned 208 × 208 sensor-mixing matrix per subject (identity at initialisation).

## Matched to the baselines

| | Baseline | Deep |
|---|---|---|
| Trials, windows | phonemes 0–0.5 s, words 0–1.0 s, words with a word2vec vector | same (raw 100 Hz samples, not 50 ms bins) |
| Folds | 4 folds; fold k tests story 3 − k | same folds; one pooled model per fold |
| Training data | one subject | all subjects' training stories |
| Phoneme / voicing score | balanced accuracy per subject | same, per subject, on the held-out story |
| Semantic score | top-10 balanced accuracy over the subject's 250 words (`vocab.csv`) | same scorer and the same `vocab.csv` (checked: identical scores on identical predictions) |

Early stopping uses 10% of the training sentences (`task`, `sequence_id`), which are held out for every subject.

**Semantic targets.** `w2v` uses the baseline's word2vec target. `lm` uses GPT-2 (layer 8): the hidden state of the
word's last token, given up to 300 preceding words of the story, so each occurrence of a word has its own target.
The LM vectors are z-scored per dimension (training rows only), because a few outlier dimensions otherwise make
every pair of words look similar. For scoring, each of the 250 candidate words is represented by the mean of its
training-story targets.

## Files

| File | Purpose |
|---|---|
| `common.py` | paths, constants; imports `decoding/decode_subjects.py` for loading |
| `build_cache.py` | pools every subject into `phonemes_X.npy` / `words_X.npy` (float16, robust-scaled per recording) plus labels and word2vec |
| `lm_embeddings.py` | GPT-2 contextual embedding per word epoch |
| `models.py` | `SubjectLayer`, `EEGNet`, `CNNTransformer`, `ClipLoss` |
| `train.py` | trains one task × model × fold, scores each subject |
| `compare.py` | deep vs. baseline per subject, paired Wilcoxon, figure |
| `slurm_cache.sh`, `slurm_train.sh`, `submit_all.sh` | cluster jobs |

## Running (from the repository root)

```bash
mkdir -p logs
sbatch deep_decoding/slurm_cache.sh             # 1. cache + GPT-2 embeddings (CPU, ~2-3 h, ~50 GB on disk)
bash deep_decoding/submit_all.sh                # 2. 8 runs x 4 folds = 32 GPU jobs
python deep_decoding/compare.py                 # 3. comparison table and figure
```

A single run: `sbatch --export=ALL,TASK=phoneme,MODEL=eegnet deep_decoding/slurm_train.sh`. For a quick check, add
`EXTRA="--epochs 2 --steps-per-epoch 200"`. To test unseen subjects (leave-subject-out), pass
`--exclude-subjects 01` (or `EXTRA="--tag loso01 --exclude-subjects 01"`): that subject is left out of training and
decoded through the average subject layer.

Inputs: the epochs in `~/workspace/meg-masc-epochs` and the baseline results in its `decoding_results/`. Outputs:
`deep_cache/` and `deep_results/<task>_<model>[_<embedding>]/fold_k/` (`scores.csv`, `predictions.csv.gz`,
`history.csv`, `config.json`, `model.pt`), and `deep_results/comparison/`.

## Caveats

- Not a reproduction of d'Ascoli et al.: no spatial attention over sensor positions (every subject has the same
  KIT sensors), smaller widths, GPT-2 rather than their language model, and the dataset is much smaller.
- The deep models have no permutation test (one would need 100 retrainings). They are compared with the baseline's
  permutation-null mean and with the baseline itself, across subjects.

## AI use

This folder was written with the help of Claude (Anthropic), an AI assistant, based on the baseline code in
`decoding/`.
