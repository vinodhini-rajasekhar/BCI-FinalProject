---
license: cc0-1.0
pretty_name: MEG-MASC word- and phoneme-onset epochs
tags:
- meg
- neuroscience
- speech
- brain-computer-interface
---

# MEG-MASC word- and phoneme-onset epochs

Preprocessed, epoched version of **MEG-MASC** (Gwilliams, Flick, Marantz, Pylkkänen, Poeppel & King,
*Introducing MEG-MASC: a high-quality magneto-encephalography dataset for evaluating natural speech
processing*, Scientific Data 10, 862, 2023, [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5)).
The original data is CC0 and hosted on OSF. This derived version is also CC0. Please cite the
original paper.

27 native English speakers listened to 4 stories while a 208-channel KIT MEG system recorded at 1 kHz.

## Preprocessing

Following the paper's minimal pipeline: 208 MEG channels, band-pass 0.5–30 Hz, epochs from −0.5 to
1.0 s around each onset, decimated to 100 Hz, baseline −0.2–0 s, clipped at the 95th percentile of
|amplitude|. Code: `preprocessing/epoch_meg_masc.py` in the project repository.

## Files

One folder per subject. For each recording (subject × session × story) and each dataset:

- `<rec>_words_X.npy` / `<rec>_phonemes_X.npy`: float32 arrays of shape (trials, 208 channels,
  151 times), in femtotesla
- `<rec>_words_labels.tsv` / `<rec>_phonemes_labels.tsv`: one row per trial, same order as X.
  Words: `word`, `word_lower`. Phonemes: `phoneme`, `phoneme_id` (0–38), `voiced`, `manner`,
  `position`, `word`. Both: subject, session, task, story, onset, condition, sequence_id, ...
- `epochs_info.json`: time axis, channel names, phoneme list, preprocessing parameters

## Download only what you need

```bash
pip install 'huggingface_hub>=2.5,<3'
hf download <this-repo> --repo-type dataset --include "sub-01/*" --include "epochs_info.json" --local-dir ./epochs
```

The full dataset is about 227 GB (roughly 10 GB per subject).
