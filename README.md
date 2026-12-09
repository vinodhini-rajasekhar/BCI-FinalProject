# Perceptual vs. Semantic Speech Decoding from Noninvasive MEG

ECE590 final project: Vinodhini Rajasekhar, Neel Nair, Areti Majumdar.

Speech BCIs that restore communication work best with invasive electrodes. This project asks which level of
heard speech can be decoded more reliably from **noninvasive** MEG: fast, low-level **phonemes** or slower
**word meaning**. We decode both from the public MEG-MASC dataset and show the results in an interactive
dashboard that replays a story word by word with the decoded word, its phonemes and the brain signals behind
them.

The full write-up is in [`report/report.pdf`](report/report.pdf).

![Dashboard](report/figures/dashboard.png)

## Results

| Task | Metric | Chance | Single trial | Averaged recordings |
|---|---|---|---|---|
| Word meaning (250 words) | top-10 accuracy, balanced | 4.0% | 4.6% | **7.0%** (p = 0.001) |
| Phoneme identity (39 classes) | balanced accuracy | 2.6% | 3.4% | **5.1%** |
| Voicing | ROC AUC | 0.50 | 0.57 | **0.69** |
| Manner of articulation (6 classes) | balanced accuracy | 16.7% | 19.5% | |

- Phoneme identity and voicing are above chance in 5 of 5 subjects (permutation p < 0.05).
- Word decoding uses 12 subjects, phoneme decoding 5. All models are tested on stories held out of training.
- Phoneme information peaks 0.2–0.3 s after onset and fades by 0.5 s; word meaning stays decodable up to 1 s.
- Averaging predictions over repeated hearings (subjects × sessions) is the biggest lever on accuracy.

Across **all 27 subjects** (single trial, [`decoding/`](decoding/README.md)), phoneme identity and voicing are
significant in 27/27 subjects, and the deep decoders in [`deep_decoding/`](deep_decoding/README.md) (EEGNet and a
CNN–transformer trained on pooled subjects) beat the linear baselines in 26–27 of 27 subjects on phonemes, voicing
and word meaning (Wilcoxon p < 1e-7).

![Time-resolved decoding](report/figures/time_resolved.png)

## Pipeline

1. **Data** ([`dataset/`](dataset/)): MEG-MASC (Gwilliams et al., 2023), 27 listeners, 4 stories, 208-channel
   KIT MEG at 1 kHz, with time-aligned word and phoneme onsets. `download.py` fetches it from OSF.
2. **Preprocessing** ([`preprocessing/`](preprocessing/)): 208 MEG channels, 0.5–30 Hz band-pass, epochs from
   −0.5 to 1.0 s around each word and phoneme onset, 100 Hz, baseline −0.2–0 s, 95th-percentile clipping.
   SLURM scripts run all subjects on the cluster; `check_decoding.py` checks that labels and signals line up.
   The epochs are also on Hugging Face (`neelnair6/meg-masc-epochs`).
3. **Word-meaning decoder** ([`decoding/word_decoder.py`](decoding/word_decoder.py)): ridge regression from
   208 sensors × 16 bins (0–0.8 s) to 100-d GloVe vectors, one model per subject, leave-one-story-out. The
   decoded vector is matched to the 250 most frequent words by cosine similarity.
4. **Phoneme decoder** ([`decoding/phoneme_decoder.py`](decoding/phoneme_decoder.py)): shrinkage LDA on
   208 sensors × 10 bins (0–0.5 s) for phoneme identity, voicing and manner, leave-one-story-out.
5. **Dashboard** ([`dashboard/`](dashboard/)): Plotly Dash app with playback, decoded word and top-10,
   decoded phonemes, MEG traces, sensor map, decoding curves, confusion matrix and transcript.

## Setup

Python 3.10 or later.

```bash
git clone https://github.com/vinodhini-rajasekhar/BCI-FinalProject.git
cd BCI-FinalProject
pip install -r requirements.txt
```

## Reproduce

```bash
# 1. epochs: from Hugging Face (or run preprocessing/epoch_meg_masc.py on the raw data)
hf download neelnair6/meg-masc-epochs --repo-type dataset --local-dir epochs \
   --include "epochs_info.json" "sub-0[1-9]/*" "sub-1[0-2]/*"
hf download fse/glove-wiki-gigaword-100 --local-dir glove

# 2. word-meaning decoder (about 10 min on 4 CPUs)
python decoding/word_decoder.py --epochs-dir epochs --glove glove/glove-wiki-gigaword-100.model \
   --subjects 01 02 03 04 05 06 07 08 09 10 11 12 --out results/words

# 3. phoneme decoder (about 2 min per subject-session)
python decoding/phoneme_decoder.py --epochs-dir epochs --subjects 01 03 04 05 06 \
   --cache-dir cache/phonemes --out results/phonemes

# 4. dashboard data for one story (task 0 = lw1)
cd dataset && unzip -o MEG-MASC_sample.zip && cd ..
python dashboard/build_bundle.py --epochs-dir epochs --results results/words \
   --phoneme-results results/phonemes --task 0 \
   --sample-fif dataset/MEG-MASC_sample/sub-01_ses-0_task-0_crop-22s-42s_meg.fif

# 5. run the dashboard, then open http://127.0.0.1:8050
python dashboard/app.py --bundle results/words/dashboard

# optional: the same dashboard as one HTML file, no server needed
python dashboard/export_static.py --bundle results/words/dashboard --out dashboard_static.html
```

`results/` already holds the metrics and predictions from the runs in the report, so steps 2–3 can be
skipped to inspect the numbers.

## Repository structure

| Path | Contents |
|---|---|
| [`dataset/`](dataset/) | MEG-MASC download script, 20 s sample recording |
| [`preprocessing/`](preprocessing/) | epoching, cluster scripts, decoding sanity check |
| [`decoding/`](decoding/) | word-meaning and phoneme decoders, all-subject linear decoding and figures |
| [`deep_decoding/`](deep_decoding/) | EEGNet and CNN–transformer decoders |
| [`dashboard/`](dashboard/) | Dash app, bundle builder, static HTML export |
| [`results/`](results/) | metrics (`metrics.json`) and per-word / per-phoneme predictions |
| [`report/`](report/) | final report (PDF and HTML source) and figures |
| [`Referred papers/`](Referred%20papers/) | proposal and background papers |

## Limitations and next steps

- Single-trial accuracy is low; strong results need averaging over listeners.
- Foundation models such as Meta's Universal Brain Model could serve as frozen feature extractors, tested on
  stories held out of their pretraining.

## References

- Gwilliams et al. (2023). Introducing MEG-MASC. *Scientific Data* 10, 862.
- d'Ascoli et al. (2024). Decoding individual words from non-invasive brain recordings across 723 participants.
- Défossez et al. (2023). Decoding speech perception from non-invasive brain recordings. *Nature Machine Intelligence*.
- Pennington, Socher & Manning (2014). GloVe: Global vectors for word representation. *EMNLP*.
