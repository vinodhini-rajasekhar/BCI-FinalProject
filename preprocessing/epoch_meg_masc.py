#!/usr/bin/env python3
"""Epoch MEG-MASC into word-onset and phoneme-onset datasets as NumPy arrays.

Two datasets are produced from every recording (one subject x session x story):

* ``words``    epochs time-locked to word onsets     -> semantic decoding
* ``phonemes`` epochs time-locked to phoneme onsets  -> phoneme decoding

For each recording and dataset this writes

* ``<rec>_<kind>_X.npy``       float array, shape (trials, channels, times), in femtotesla
* ``<rec>_<kind>_labels.tsv``  one row per trial (same order as X) with the labels
                               and metadata (subject, session, story, onset, ...)

plus one ``epochs_info.json`` with the time axis, channel names and all parameters.

Preprocessing follows the "Minimal preprocessing" section of the MEG-MASC paper
(Gwilliams et al., 2023) and the authors' reference code (kingjr/meg-masc,
``check_decoding.py``):

1. keep the 208 MEG channels (drop reference, misc and stim channels)
2. band-pass filter the continuous data 0.5-30 Hz (MNE defaults)
3. epoch around onsets, decimate 10x (1 kHz -> 100 Hz), baseline-correct on -0.2-0 s
4. clip at the 95th percentile of |amplitude| and re-baseline, twice

The only deliberate difference from the paper is the epoch window: the paper uses
-0.2 to 0.6 s; this script defaults to -0.5 to 1.0 s (change with --tmin/--tmax).

Examples
--------
    # The 20 s sample in the repo (unzip dataset/MEG-MASC_sample.zip first)
    python preprocessing/epoch_meg_masc.py --sample dataset/MEG-MASC_sample

    # Full BIDS data downloaded with dataset/download.py
    python preprocessing/epoch_meg_masc.py --subjects 01 02
    python preprocessing/epoch_meg_masc.py            # all subjects

Loading the result in Python
----------------------------
    from preprocessing.epoch_meg_masc import load_epochs
    X, labels, info = load_epochs("dataset/meg-masc/derivatives/epochs", "phonemes",
                                  subjects=["01"])
    y = labels["phoneme_id"].to_numpy()          # 39-class phoneme identity
"""

import argparse
import ast
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BIDS = REPO / "dataset" / "meg-masc"
KINDS = ("words", "phonemes")
UNIT_SCALE = 1e15  # Tesla -> femtotesla

# The 39 ARPAbet phonemes used in MEG-MASC (stress and position markers removed).
# manner: vowel, stop, affricate, fricative, nasal, approximant
PHONEME_FEATURES = {
    # vowels (all voiced)
    "aa": (1, "vowel"), "ae": (1, "vowel"), "ah": (1, "vowel"), "ao": (1, "vowel"),
    "aw": (1, "vowel"), "ay": (1, "vowel"), "eh": (1, "vowel"), "er": (1, "vowel"),
    "ey": (1, "vowel"), "ih": (1, "vowel"), "iy": (1, "vowel"), "ow": (1, "vowel"),
    "oy": (1, "vowel"), "uh": (1, "vowel"), "uw": (1, "vowel"),
    # stops
    "b": (1, "stop"), "d": (1, "stop"), "g": (1, "stop"),
    "p": (0, "stop"), "t": (0, "stop"), "k": (0, "stop"),
    # affricates
    "jh": (1, "affricate"), "ch": (0, "affricate"),
    # fricatives
    "v": (1, "fricative"), "dh": (1, "fricative"), "z": (1, "fricative"), "zh": (1, "fricative"),
    "f": (0, "fricative"), "th": (0, "fricative"), "s": (0, "fricative"), "sh": (0, "fricative"),
    "hh": (0, "fricative"),
    # nasals
    "m": (1, "nasal"), "n": (1, "nasal"), "ng": (1, "nasal"),
    # approximants
    "l": (1, "approximant"), "r": (1, "approximant"), "w": (1, "approximant"), "y": (1, "approximant"),
}
PHONEMES = sorted(PHONEME_FEATURES)  # phoneme_id = index in this list
POSITIONS = {"B": "begin", "I": "inside", "E": "end", "S": "single"}

COMMON_COLS = ["subject", "session", "task", "story", "onset", "duration", "condition",
               "sequence_id", "word_index", "speech_rate", "voice", "sound"]


# --------------------------------------------------------------------------- labels
def parse_events(events_tsv):
    """Read a MEG-MASC events.tsv and expand its ``trial_type`` dicts into columns."""
    ev = pd.read_csv(events_tsv, sep="\t")
    meta = pd.DataFrame([ast.literal_eval(t) for t in ev["trial_type"]])
    meta["onset"] = ev["onset"].to_numpy()
    meta["duration"] = ev["duration"].to_numpy()
    return meta


def build_labels(meta, kind):
    """Return the label table for one dataset (``words`` or ``phonemes``)."""
    words = meta[meta["kind"] == "word"].copy()
    words["word_lower"] = words["word"].str.lower()
    if kind == "words":
        cols = ["word", "word_lower"] + [c for c in COMMON_COLS if c in words]
        return words[cols].reset_index(drop=True)

    ph = meta[meta["kind"] == "phoneme"].copy()
    parts = ph["phoneme"].str.split("_", n=1)
    ph["phoneme_raw"] = ph["phoneme"]
    ph["phoneme"] = parts.str[0]
    ph["position"] = parts.str[1].map(POSITIONS)
    unknown = set(ph["phoneme"]) - set(PHONEMES)
    if unknown:
        print(f"  warning: dropping {len(ph[ph.phoneme.isin(unknown)])} phonemes with "
              f"unknown labels {sorted(unknown)}", file=sys.stderr)
        ph = ph[~ph["phoneme"].isin(unknown)]
    ph["phoneme_id"] = ph["phoneme"].map(PHONEMES.index)
    ph["voiced"] = ph["phoneme"].map(lambda p: PHONEME_FEATURES[p][0])
    ph["manner"] = ph["phoneme"].map(lambda p: PHONEME_FEATURES[p][1])

    # The word each phoneme belongs to: the latest word starting at or before it.
    ph = pd.merge_asof(ph.sort_values("onset"),
                       words[["onset", "word"]].sort_values("onset"),
                       on="onset", direction="backward", suffixes=("_x", ""))
    cols = ["phoneme", "phoneme_id", "phoneme_raw", "position", "voiced", "manner", "word"]
    cols += [c for c in COMMON_COLS if c in ph]
    return ph[cols].reset_index(drop=True)


# ------------------------------------------------------------------------ epoching
def preprocess_raw(raw, l_freq, h_freq):
    raw = raw.pick("mag")  # KIT axial gradiometers are typed "mag" in MNE: 208 channels
    if len(raw.ch_names) != 208:
        print(f"  warning: expected 208 MEG channels, got {len(raw.ch_names)}", file=sys.stderr)
    raw.load_data().filter(l_freq, h_freq, n_jobs=1, verbose="ERROR")
    return raw


def clip_and_baseline(epochs, percentile):
    """Reference-code robustness step: clip at the |amplitude| percentile, re-baseline, twice."""
    for _ in range(2):
        data = epochs._data
        th = np.percentile(np.abs(data), percentile)
        np.clip(data, -th, th, out=data)
        epochs.apply_baseline(epochs.baseline, verbose="ERROR")
    return epochs


def make_epochs(raw, labels, args):
    import mne

    sfreq = raw.info["sfreq"]
    samples = raw.first_samp + np.round(labels["onset"].to_numpy() * sfreq).astype(int)
    events = np.c_[samples, np.zeros(len(samples), int), np.ones(len(samples), int)]
    epochs = mne.Epochs(raw, events, tmin=args.tmin, tmax=args.tmax, decim=args.decim,
                        baseline=tuple(args.baseline), metadata=labels, preload=True,
                        event_repeated="drop", reject=None, verbose="ERROR")
    return clip_and_baseline(epochs, args.clip_percentile)


def process_recording(raw, meta, rec_name, ids, out_dir, args):
    """Epoch one recording into each requested dataset and save X / labels."""
    raw = preprocess_raw(raw, args.l_freq, args.h_freq)
    info = None
    for kind in args.kinds:
        labels = build_labels(meta, kind)
        for k, v in ids.items():
            labels[k] = v
        epochs = make_epochs(raw, labels, args)
        X = (epochs.get_data(copy=False) * UNIT_SCALE).astype(args.dtype)
        kept = epochs.metadata.reset_index(drop=True)
        x_path = out_dir / f"{rec_name}_{kind}_X.npy"
        x_tmp = out_dir / f"{rec_name}_{kind}_X.npy.{os.getpid()}.part"
        with x_tmp.open("wb") as f:
            np.save(f, X)
        x_tmp.replace(x_path)
        labels_path = out_dir / f"{rec_name}_{kind}_labels.tsv"
        labels_tmp = out_dir / f"{rec_name}_{kind}_labels.tsv.{os.getpid()}.part"
        kept.to_csv(labels_tmp, sep="\t", index=False)
        labels_tmp.replace(labels_path)
        print(f"  {kind:<9} X {X.shape} ({X.nbytes / 1e6:.0f} MB), "
              f"{len(labels) - len(kept)} trials dropped at recording edges", file=sys.stderr)
        info = dict(times=epochs.times.round(6).tolist(), ch_names=epochs.ch_names,
                    sfreq=epochs.info["sfreq"])
    return info


# --------------------------------------------------------------------------- inputs
def iter_bids(args):
    """Yield (raw, meta, rec_name, ids) for every BIDS recording that matches the filters."""
    import mne_bids

    root = Path(args.bids_root)
    subjects = args.subjects or sorted(p.name[4:] for p in root.glob("sub-*") if p.is_dir())
    for sub in subjects:
        for ses in args.sessions:
            for task in args.tasks:
                bp = mne_bids.BIDSPath(root=root, subject=sub, session=ses, task=task,
                                       datatype="meg")
                events_tsv = bp.copy().update(suffix="events", extension=".tsv").fpath
                if not events_tsv.exists():
                    continue
                rec = f"sub-{sub}_ses-{ses}_task-{task}"
                if args.skip_existing and recording_outputs_complete(args.out, sub, rec, args.kinds):
                    print(f"{rec}: already done, skipping", file=sys.stderr)
                    args.n_skipped += 1
                    continue
                try:
                    raw = mne_bids.read_raw_bids(bp, verbose="ERROR")
                except (FileNotFoundError, OSError) as exc:
                    print(f"{rec}: cannot read raw MEG ({exc}), skipping", file=sys.stderr)
                    continue
                yield raw, parse_events(events_tsv), rec, dict(subject=sub, session=ses, task=task)


def iter_sample(sample_dir):
    """Yield the single cropped recording in the repo sample (MEG-MASC_sample/)."""
    import mne

    sample_dir = Path(sample_dir)
    fif = next(sample_dir.glob("*_meg.fif"))
    rec = fif.name.replace("_meg.fif", "")
    raw = mne.io.read_raw_fif(fif, verbose="ERROR")
    # events.tsv onsets are relative to the start of the crop, i.e. to raw.first_samp
    meta = parse_events(fif.with_name(f"{rec}_events.tsv"))
    ids = dict(subject="01", session="0", task="0")
    yield raw, meta, rec, ids


# --------------------------------------------------------------------------- output checks
def epoch_pair_complete(out_dir, rec_name, kind):
    """True when one saved X/labels pair is present and internally consistent."""
    x_path = out_dir / f"{rec_name}_{kind}_X.npy"
    labels_path = out_dir / f"{rec_name}_{kind}_labels.tsv"
    if not x_path.exists() or not labels_path.exists():
        return False
    try:
        X = np.load(x_path, mmap_mode="r")
        n_trials = X.shape[0]
    except Exception as exc:
        print(f"{rec_name} {kind}: cannot read saved X ({exc}), reprocessing", file=sys.stderr)
        return False
    try:
        with labels_path.open() as f:
            n_labels = max(sum(1 for _ in f) - 1, 0)
    except OSError as exc:
        print(f"{rec_name} {kind}: cannot read saved labels ({exc}), reprocessing", file=sys.stderr)
        return False
    if n_trials != n_labels:
        print(f"{rec_name} {kind}: saved X has {n_trials} trials but labels have "
              f"{n_labels} rows, reprocessing", file=sys.stderr)
        return False
    return True


def recording_outputs_complete(out, sub, rec_name, kinds):
    """True when a recording and the shared metadata file are safe to skip."""
    out = Path(out)
    if not (out / "epochs_info.json").exists():
        return False
    rec_dir = out / f"sub-{sub}"
    return all(epoch_pair_complete(rec_dir, rec_name, kind) for kind in kinds)


# ---------------------------------------------------------------------------- load
def load_epochs(epochs_dir, kind, subjects=None, sessions=None, tasks=None, mmap=False):
    """Concatenate saved epochs into (X, labels, info).

    X: (trials, channels, times) array; labels: DataFrame with one row per trial;
    info: dict with ``times``, ``ch_names``, ``sfreq`` and the preprocessing parameters.
    With ``mmap=True`` and a single recording, X is memory-mapped instead of loaded.
    """
    epochs_dir = Path(epochs_dir)
    info = json.loads((epochs_dir / "epochs_info.json").read_text())
    Xs, labels = [], []
    for f in sorted(epochs_dir.glob(f"sub-*/*_{kind}_X.npy")):
        lab = pd.read_csv(str(f).replace("_X.npy", "_labels.tsv"), sep="\t",
                          dtype={"subject": str, "session": str, "task": str})
        if subjects and lab["subject"].iloc[0] not in subjects:
            continue
        if sessions and lab["session"].iloc[0] not in sessions:
            continue
        if tasks and lab["task"].iloc[0] not in tasks:
            continue
        Xs.append(np.load(f, mmap_mode="r" if mmap else None))
        labels.append(lab)
    if not Xs:
        raise FileNotFoundError(f"no {kind} epochs matching the filters in {epochs_dir}")
    X = Xs[0] if len(Xs) == 1 else np.concatenate(Xs)
    return X, pd.concat(labels, ignore_index=True), info


# ---------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_argument_group("input")
    src.add_argument("--bids-root", default=str(DEFAULT_BIDS),
                     help="BIDS root from dataset/download.py (default: %(default)s)")
    src.add_argument("--sample", metavar="DIR",
                     help="use the extracted repo sample folder (MEG-MASC_sample/) instead of BIDS")
    src.add_argument("--subjects", nargs="+", help="two-digit subject ids (default: all found)")
    src.add_argument("--sessions", nargs="+", default=["0", "1"], choices=["0", "1"])
    src.add_argument("--tasks", nargs="+", default=["0", "1", "2", "3"], choices=["0", "1", "2", "3"])
    src.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS,
                     help="datasets to make (default: both)")
    pp = p.add_argument_group("preprocessing")
    pp.add_argument("--tmin", type=float, default=-0.5, help="epoch start, s (default: %(default)s)")
    pp.add_argument("--tmax", type=float, default=1.0, help="epoch end, s (default: %(default)s)")
    pp.add_argument("--baseline", type=float, nargs=2, default=[-0.2, 0.0],
                    help="baseline window, s (default: -0.2 0.0, as in the paper)")
    pp.add_argument("--l-freq", type=float, default=0.5, help="high-pass, Hz (default: %(default)s)")
    pp.add_argument("--h-freq", type=float, default=30.0, help="low-pass, Hz (default: %(default)s)")
    pp.add_argument("--decim", type=int, default=10,
                    help="decimation factor; 10 gives 100 Hz (default: %(default)s)")
    pp.add_argument("--clip-percentile", type=float, default=95.0,
                    help="clip |amplitude| above this percentile (default: %(default)s)")
    out = p.add_argument_group("output")
    out.add_argument("--out", help="output folder (default: <bids-root>/derivatives/epochs, "
                                   "or <sample>/epochs with --sample)")
    out.add_argument("--dtype", default="float32", choices=["float32", "float16"],
                     help="float16 halves disk use (default: %(default)s)")
    out.add_argument("--skip-existing", action="store_true",
                     help="skip recordings whose outputs already exist")
    args = p.parse_args()
    if args.subjects:
        args.subjects = [s.zfill(2) for s in args.subjects]
    if args.out is None:
        args.out = str(Path(args.sample) / "epochs" if args.sample
                       else Path(args.bids_root) / "derivatives" / "epochs")

    import mne
    mne.set_log_level("ERROR")

    recordings = iter_sample(args.sample) if args.sample else iter_bids(args)
    info, n = None, 0
    args.n_skipped = 0
    for raw, meta, rec, ids in recordings:
        print(f"{rec}", file=sys.stderr)
        rec_dir = Path(args.out) / f"sub-{ids['subject']}"
        rec_dir.mkdir(parents=True, exist_ok=True)
        info = process_recording(raw, meta, rec, ids, rec_dir, args) or info
        n += 1

    if info is None and args.n_skipped:
        print(f"Nothing to do: all {args.n_skipped} matching recording(s) already done.",
              file=sys.stderr)
        return
    if info is None:
        sys.exit("No recordings processed. Check --bids-root / --sample and the filters.")
    info.update(units="fT", shape="(trials, channels, times)", phonemes=PHONEMES,
                params={k: v for k, v in vars(args).items()
                        if k in ("tmin", "tmax", "baseline", "l_freq", "h_freq", "decim",
                                 "clip_percentile", "dtype")})
    # Parallel jobs write the same content; write-then-rename so readers never see half a file.
    tmp = Path(args.out) / f"epochs_info.json.{os.getpid()}.part"
    tmp.write_text(json.dumps(info, indent=1))
    tmp.replace(Path(args.out) / "epochs_info.json")
    print(f"Done: {n} recording(s) -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
