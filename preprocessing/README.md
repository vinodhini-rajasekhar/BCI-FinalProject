# Preprocessing

[`epoch_meg_masc.py`](epoch_meg_masc.py) turns MEG-MASC recordings into two epoched datasets, saved
as NumPy arrays of shape **trials × channels × time**, with one label table per array:

| Dataset | Time-locked to | Used for | Main labels |
|---|---|---|---|
| `words` | word onsets | semantic decoding | `word`, `word_lower` |
| `phonemes` | phoneme onsets | phoneme decoding | `phoneme` (39 classes), `phoneme_id` (0–38), `voiced` (0/1), `manner` |

For a one-page summary for the team (where the data is, how to download and load it, the decoding
check, open decisions), open [`handoff.html`](handoff.html) in a browser.

## Pipeline

This follows the "Minimal preprocessing" section of the MEG-MASC paper (Gwilliams et al., 2023) and
the authors' reference code ([kingjr/meg-masc](https://github.com/kingjr/meg-masc), `check_decoding.py`):

1. Keep the 208 MEG channels (drop the 16 reference, 32 misc and stim channels).
2. Band-pass filter the continuous recording at 0.5–30 Hz (MNE defaults).
3. Epoch around each onset and decimate 10× (1 kHz → 100 Hz). Baseline-correct on −0.2–0 s.
4. Clip at the 95th percentile of |amplitude| and re-baseline. Do this twice, as in the reference code.

The epoch window is **−0.5 to 1.0 s** (151 samples at 100 Hz). This is the one change from the paper,
which uses −0.2 to 0.6 s. Every parameter can be changed on the command line (`--help`).

## Run

```bash
pip install -r requirements.txt
```

On the 20 s sample in the repo (outputs go to `dataset/MEG-MASC_sample/epochs/`):

```bash
cd dataset && unzip MEG-MASC_sample.zip && cd ..
python preprocessing/epoch_meg_masc.py --sample dataset/MEG-MASC_sample
```

On the full data from [`dataset/download.py`](../dataset/download.py) (outputs go to
`dataset/meg-masc/derivatives/epochs/`, which is git-ignored):

```bash
python dataset/download.py --subjects 01
python preprocessing/epoch_meg_masc.py --subjects 01
```

Useful options: `--kinds words` or `--kinds phonemes` to make one dataset, `--tmin/--tmax` for the
window, `--dtype float16` to halve disk use, and `--skip-existing` to resume.

## Running on the Duke CS cluster

[`slurm_epoch.sh`](slurm_epoch.sh) runs one subject per SLURM array task on the `compsci` (CPU)
partition. Data goes to `/usr/project/xtmp/$USER/meg-masc`, the large scratch space. It is not backed
up, so keep anything important in the repository or elsewhere. Do the heavy work in jobs, not on the
login node.

One-time setup, from your home directory on `login.cs.duke.edu`:

```bash
git clone -b preprocessing-epochs https://github.com/vinodhini-rajasekhar/BCI-FinalProject.git
cd BCI-FinalProject
python3 -m venv ~/venvs/bci
~/venvs/bci/bin/pip install -r requirements.txt
mkdir -p logs /usr/project/xtmp/$USER
```

Download the shared metadata (participants, events and sidecars for all subjects, under 1 GB, no raw
MEG) once, so parallel jobs do not write the same files at the same time:

```bash
srun -p compsci --mem=4G --time=1:00:00 ~/venvs/bci/bin/python dataset/download.py --no-meg --no-stimuli --out /usr/project/xtmp/$USER/meg-masc
```

Test on subject 01, then run all 27 (at most 6 at a time):

```bash
sbatch --array=1 preprocessing/slurm_epoch.sh
sbatch preprocessing/slurm_epoch.sh
```

Check jobs with `squeue -u $USER` and read logs in `logs/`. Outputs land in
`/usr/project/xtmp/$USER/meg-masc/derivatives/epochs/`. Pass extra script options with `EXTRA`, for
example `EXTRA="--dtype float16" sbatch preprocessing/slurm_epoch.sh`.

## Decoding check

[`check_decoding.py`](check_decoding.py) repeats the MEG-MASC paper's validation on the saved epochs:
a linear classifier (StandardScaler + LDA) is trained on the 208 sensors at each time point, with
folds split by sentence, and scored with ROC AUC (chance 0.5). It decodes phoneme voicing and
frequent vs. rare words. If labels and brain data line up, AUC stays near 0.5 before onset and rises
above it from about 0.1 s. It saves a plot and a CSV in `<epochs_dir>/decoding_check/`.

```bash
srun -p compsci --mem=32G --time=1:00:00 ~/venvs/bci/bin/python preprocessing/check_decoding.py /usr/project/xtmp/$USER/meg-masc/derivatives/epochs --subject 01 --session 0
```

## Output

```
epochs/
  epochs_info.json                          times (s), channel names, sfreq, units, phoneme list, parameters
  sub-01/
    sub-01_ses-0_task-0_words_X.npy         (n_words, 208, 151) float32, femtotesla
    sub-01_ses-0_task-0_words_labels.tsv    one row per trial, same order as X
    sub-01_ses-0_task-0_phonemes_X.npy
    sub-01_ses-0_task-0_phonemes_labels.tsv
    ...
```

There is one file pair per recording (subject × session × story). Every label table also has
`subject`, `session`, `task`, `story`, `onset`, `duration`, `condition` (`sentence`, `word_list` or
`pseudo_words`), `sequence_id`, `word_index`, `speech_rate`, `voice` and `sound`, so you can split
by story or subject, or filter out word lists. Phoneme rows also include `phoneme_raw` (for example
`t_B`), `position` in the word (begin, inside, end, single) and the `word` the phoneme belongs to.
Trials whose window runs past the start or end of a recording are dropped.

Load and concatenate in Python:

```python
from preprocessing.epoch_meg_masc import load_epochs

X, labels, info = load_epochs("dataset/meg-masc/derivatives/epochs", "phonemes", subjects=["01"])
y = labels["phoneme_id"].to_numpy()   # or labels["voiced"], or labels["word"] for the words dataset
times = info["times"]
```

## Notes

- **Size.** The phoneme windows (1.5 s) are much longer than a phoneme (~80 ms), so the data is
  duplicated many times. Each epoch is about 126 KB in float32. Estimated from the story lengths,
  that is roughly **1 GB of word epochs and 4 GB of phoneme epochs per session**, or about 240 GB for
  all 27 subjects. Process a few subjects at a time, use `--dtype float16`, or use a shorter window
  for phonemes (for example `--kinds phonemes --tmin -0.2 --tmax 0.6`).
- **Voicing.** The `voiced` column uses standard ARPAbet phonetics. The reference code's
  `phoneme_info.csv` marks `th` as voiced, which is wrong, so it is not used here.
- **Not done (as in the paper):** ICA, bad-channel interpolation and reference-sensor noise
  removal. MEG-MASC has no EOG/ECG channels, so ICA components would have to be picked by hand.
- **Check.** On the sample, word and phoneme times line up with the labels embedded in the `.fif`,
  and the averaged phoneme response has a peak near 100–120 ms, where the auditory response is
  expected. But the 20 s sample gives only 56 word and 203 phoneme epochs, and noise peaks elsewhere
  in the window are as large, so it does not show the response convincingly. The sample is for
  testing code. The output should be checked on at least one full subject, where the average over
  tens of thousands of phonemes should show a clear peak around 100 ms.
