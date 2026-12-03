# Dataset

This project uses **MEG-MASC** (Gwilliams et al., 2023), as stated in the
[project proposal](../Referred%20papers/ECE590_ProjectProposal.pdf). The full dataset is about 107 GB,
so it is **not** stored in git. This folder holds a small real sample as a zip (`MEG-MASC_sample.zip`),
a download script for the full data, and notes on the other MEG datasets used by the papers in
[`Referred papers/`](../Referred%20papers/).

## MEG-MASC

| | |
|---|---|
| Paper | Gwilliams, Flick, Marantz, Pylkkänen, Poeppel & King, *Introducing MEG-MASC: a high-quality magneto-encephalography dataset for evaluating natural speech processing*, Scientific Data 10, 862 (2023), [doi:10.1038/s41597-023-02752-5](https://doi.org/10.1038/s41597-023-02752-5) |
| Hosting | OSF, split over four public components that form one BIDS dataset: [ag3kj](https://osf.io/ag3kj/) (main: root metadata, stimuli, first subjects), [h2tzn](https://osf.io/h2tzn/) (Part 2), [u5327](https://osf.io/u5327/) (Part 3), [dr4wy](https://osf.io/dr4wy/) (Part 4) |
| License | CC0 1.0 Universal (public domain), on all four OSF components. No data-access agreement needed. |
| Format | BIDS. Raw MEG in KIT `.con` files with `.mrk` marker coils and `.pos` head shapes |
| Content | 27 native English speakers, 208-channel KIT MEG at 1 kHz, listening to 4 stories (`task-0` lw1, `task-1` cable_spool_fort, `task-2` easy_money, `task-3` the_black_willow) in 2 sessions of about 1 hour each (5 subjects have only 1 session). Each `*_events.tsv` has time-aligned word and phoneme onsets |
| Code | [kingjr/meg-masc](https://github.com/kingjr/meg-masc) |

### Size (from the OSF API, Nov 2026)

| What | Files | Size |
|---|---|---|
| Whole dataset | 1,324 | 107.3 GB |
| Raw MEG `.con` | 196 | 105.6 GB (each recording is 0.2–1.0 GB) |
| Everything except raw MEG (`--no-meg`: events, sidecars, stimuli incl. audio) | 897 | 0.97 GB |
| One subject, all sessions and stories | ~50 | 2.1–4.7 GB (median 4.3 GB) |

### Download

[`download.py`](download.py) needs only the Python standard library. It merges the four OSF components
into one BIDS tree at `dataset/meg-masc/`, which is git-ignored. It skips files that are already
downloaded at the right size, so you can re-run it to resume.

OSF rate-limits its API (HTTP 429 "Too Many Requests"). The script then waits and retries, and it
saves the file list of each OSF component in `meg-masc/.osf_listing/`, so later runs skip the slow
listing step (use `--refresh-listing` to list again). For higher rate limits, create a personal access
token on osf.io (Settings, Personal access tokens) and put it in the `OSF_TOKEN` environment variable.

```bash
python dataset/download.py --dry-run                     # list files and total size only
python dataset/download.py --no-meg                      # everything except raw MEG (~1 GB)
python dataset/download.py --subjects 01 02 --sessions 0 # a few subjects
python dataset/download.py                               # full dataset (~107 GB)
python dataset/download.py --help                        # filters: --tasks, --no-audio, --no-stimuli, --out
```

Load a recording with [MNE-BIDS](https://mne.tools/mne-bids/):

```python
from mne_bids import BIDSPath, read_raw_bids
raw = read_raw_bids(BIDSPath(root="dataset/meg-masc", subject="01", session="0",
                             task="0", datatype="meg"))
```

### Sample: `MEG-MASC_sample.zip` (16.7 MB zipped, 21.8 MB extracted, 54 files)

Extract it inside `dataset/`. The extracted `MEG-MASC_sample/` folder is git-ignored, so only the zip is
stored in the repository:

```bash
cd dataset && unzip MEG-MASC_sample.zip
```

```python
import mne
raw = mne.io.read_raw_fif("dataset/MEG-MASC_sample/sub-01_ses-0_task-0_crop-22s-42s_meg.fif")
print(raw.annotations[:5])
```

Contents of `MEG-MASC_sample/`:

- `sub-01_ses-0_task-0_crop-22s-42s_meg.fif`: 20 s of **unmodified** raw MEG from
  sub-01, session 0, story `lw1` (seconds 22–42; the first word starts at 23.5 s). All 257 channels
  (208 MEG, reference, misc and stim) at 1 kHz, saved as float32 FIF. The 269 word, phoneme and sound
  events in this window are embedded as MNE annotations, for example `word/Tara` or `phoneme/t_B`.
- `sub-01_ses-0_task-0_crop-22s-42s_events.tsv`: the same events, with times relative to
  the start of the crop.
- `bids/`: the original BIDS files for that recording, without the raw `.con`/`.mrk`:
  root metadata (`README.txt`, `dataset_description.json`, `participants.*`), the full-story
  `events.tsv`, `channels.tsv`, `meg.json`, `coordsystem.json`, the ELP head shape, and all
  stimulus text (`stimuli/text*`). Stimulus audio is not included (181 MB); get it with the download
  script.

The sample is for testing loading and preprocessing code and the dashboard. It is too small to train
or evaluate a model.

## Other MEG datasets used by the referred papers

These are listed for reference only. The download script does not fetch them.

| Paper | Dataset | Where | License / access | Size |
|---|---|---|---|---|
| Lévy et al., *Brain-to-Text Decoding: A Non-invasive Approach via Typing* (Meta, Brain2Qwerty v1) | SpanishBCBL: typing MEG, Spanish | [huggingface.co/datasets/bcbl190626/SpanishBCBL](https://huggingface.co/datasets/bcbl190626/SpanishBCBL) | CC BY-NC 4.0, public, not gated | ~280 GB |
| Zhang, Lévy et al., *Accurate Decoding of Natural Sentences from Non-Invasive Brain Recordings* (Brain2Qwerty v2) | EnglishBCBL: typing MEG, English, 9 subjects × ~10 h | **Not public.** The [brain2qwerty repo](https://github.com/facebookresearch/brain2qwerty) says it is "under embargo until the paper acceptation" | Not available | Not available |
| Landau, Jayalath & Parker Jones, *The Semantic Bottleneck* (arXiv:2609.10296) | LibriBrain: single-subject listening MEG, Sherlock Holmes audiobooks | [huggingface.co/datasets/pnpl/LibriBrain](https://huggingface.co/datasets/pnpl/LibriBrain) | CC BY-NC 4.0, public, not gated | ~552 GB |

The typing datasets are **not** compatible with this project's design. They record typing (speech
production), not listening, and SpanishBCBL is in Spanish. LibriBrain is a listening dataset with
phoneme labels, so it could serve later as an extra single-subject benchmark.
To get a subset of either Hugging Face dataset without the whole repo, use, for example,
`huggingface-cli download pnpl/LibriBrain --repo-type dataset --include "<pattern>" --local-dir dataset/LibriBrain`.
