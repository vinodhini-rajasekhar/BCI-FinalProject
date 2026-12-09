"""Shared paths, constants and helpers for the deep decoders.

Loading reuses decoding/decode_subjects.py (load_recordings, window_indices, windows, vocab size)
so the deep models see exactly the trials, windows and folds the linear baselines saw.
"""

import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "decoding"))

import decode_subjects as base  # noqa: E402  (baseline code: loading, windows, constants)

DEFAULT_DATA = base.DEFAULT_DATA
DEFAULT_CACHE = os.path.join(DEFAULT_DATA, "deep_cache")
DEFAULT_OUT = os.path.join(DEFAULT_DATA, "deep_results")
DEFAULT_BASELINE = os.path.join(DEFAULT_DATA, "decoding_results")

N_FOLDS = base.N_FOLDS
N_VOCAB = base.N_VOCAB
TOP_K = base.TOP_K
KINDS = {"phonemes": base.PHONEME_WIN, "words": base.WORD_WIN}

# Fold k of the baselines tests story (task) 3 - k in every subject: GroupKFold over the 4 tasks,
# checked across all 27 settings.json files (fold_test_tasks == [[3], [2], [1], [0]]).
# Hard-coded because GroupKFold on pooled data orders groups by size and could differ.
FOLD_TEST_TASK = {0: 3, 1: 2, 2: 1, 3: 0}

CLIP_VALUE = 20.0  # robust-scaled data are clipped to +/- this (as in Defossez et al., 2023)


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def sub_name(s):
    return s if str(s).startswith("sub-") else f"sub-{int(s):02d}"


def check_baseline_folds(baseline_dir):
    """Confirm the hard-coded fold -> story mapping against the baseline settings, if present."""
    f = os.path.join(baseline_dir, "sub-01", "settings.json")
    if not os.path.exists(f):
        return
    with open(f) as fh:
        got = json.load(fh)["phonemes"]["fold_test_tasks"]
    want = [[FOLD_TEST_TASK[k]] for k in range(N_FOLDS)]
    assert got == want, f"baseline folds {got} != {want}"


def load_cache(cache_dir, kind, mmap=True):
    """X: (n, 208, n_times) float16 memmap; meta: one row per trial (labels + subject, trial_index)."""
    import pandas as pd
    X = np.load(os.path.join(cache_dir, f"{kind}_X.npy"), mmap_mode="r" if mmap else None)
    meta = pd.read_pickle(os.path.join(cache_dir, f"{kind}_meta.pkl"))
    with open(os.path.join(cache_dir, "cache_info.json")) as fh:
        info = json.load(fh)
    assert len(X) == len(meta)
    return X, meta, info
