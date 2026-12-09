"""Pool all subjects' epochs into one compact array per epoch type, for GPU training.

The 27 subjects together have 1.5 M phoneme epochs (177 GB) and 0.42 M word epochs (50 GB) at
208 x 151 float32, too much to hold in memory. This script reads each subject with the baseline's
load_recordings (same file order, so `trial_index` matches the baseline prediction CSVs) and writes:

    <cache>/phonemes_X.npy     (n, 208, 50)  float16, 0-0.5 s  (the baseline phoneme window)
    <cache>/words_X.npy        (n, 208, 100) float16, 0-1.0 s  (the baseline word window)
    <cache>/{kind}_meta.pkl    labels + subject, trial_index, recording_trial
    <cache>/words_w2v.npy      (n, 300) word2vec of word_lower (zeros where missing; see has_w2v)
    <cache>/cache_info.json

Scaling (label-free, per recording): each channel minus its median, divided by its IQR / 1.349
(a robust SD), computed over all epochs and time points of that recording; then clipped to +/- 20.

Usage:
    python deep_decoding/build_cache.py                       # all subjects, both kinds
    python deep_decoding/build_cache.py --subjects 03 --cache /tmp/x   # quick test
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from common import CLIP_VALUE, DEFAULT_CACHE, DEFAULT_DATA, KINDS, base, log, sub_name


def robust_scale(X):
    """X: (n, ch, t) for one recording -> scaled in place-safe copy (float32)."""
    flat = X.transpose(1, 0, 2).reshape(X.shape[1], -1)
    q25, med, q75 = np.percentile(flat, [25, 50, 75], axis=1)
    scale = (q75 - q25) / 1.349
    scale[scale == 0] = 1.0
    return (X - med[None, :, None]) / scale[None, :, None]


def count_trials(data_dir, subs, kind):
    n = {}
    for sub in subs:
        files = sorted(glob.glob(os.path.join(data_dir, sub, f"{sub}_ses-*_task-*_{kind}_X.npy")))
        n[sub] = sum(np.load(f, mmap_mode="r").shape[0] for f in files)
    return n


def build_kind(args, subs, kind, times):
    i0, i1 = base.window_indices(times, *KINDS[kind])
    counts = count_trials(args.data_dir, subs, kind)
    n_total = sum(counts.values())
    log(f"{kind}: {n_total} trials, window samples [{i0}, {i1}) -> {i1 - i0} time points")

    out = np.lib.format.open_memmap(os.path.join(args.cache, f"{kind}_X.npy.tmp"), mode="w+",
                                    dtype=np.float16, shape=(n_total, 208, i1 - i0))
    metas, pos = [], 0
    for sub in subs:
        X, labels, files = base.load_recordings(args.data_dir, sub, kind)
        assert len(X) == counts[sub]
        rec = labels["session"].astype(str) + "_" + labels["task"].astype(str)
        for r in pd.unique(rec):
            m = (rec == r).to_numpy()
            Xs = robust_scale(X[m].astype(np.float32))
            out[pos + np.where(m)[0]] = np.clip(Xs[:, :, i0:i1], -CLIP_VALUE, CLIP_VALUE).astype(np.float16)
        labels = labels.copy()
        labels["subject"] = sub
        labels["trial_index"] = np.arange(len(labels))   # same index as the baseline prediction CSVs
        metas.append(labels)
        pos += len(X)
        log(f"{kind} {sub}: {len(X)} trials from {len(files)} recordings")
        del X
    out.flush()
    del out
    os.replace(os.path.join(args.cache, f"{kind}_X.npy.tmp"), os.path.join(args.cache, f"{kind}_X.npy"))
    meta = pd.concat(metas, ignore_index=True)
    meta.to_pickle(os.path.join(args.cache, f"{kind}_meta.pkl"))
    return meta, (i0, i1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--kinds", nargs="*", default=list(KINDS), choices=list(KINDS))
    ap.add_argument("--no-w2v", action="store_true", help="skip word2vec (semantic decoding needs it)")
    args = ap.parse_args()

    with open(os.path.join(args.data_dir, "epochs_info.json")) as f:
        info = json.load(f)
    times = np.asarray(info["times"])
    subs = ([sub_name(s) for s in args.subjects] if args.subjects else
            sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.data_dir, "sub-*"))))
    os.makedirs(args.cache, exist_ok=True)

    info_path = os.path.join(args.cache, "cache_info.json")
    cache_info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    cache_info.update({"data_dir": args.data_dir, "subjects": subs, "sfreq": info["sfreq"],
                       "ch_names": info["ch_names"], "dtype": "float16",
                       "scaling": "per recording and channel: (x - median) / (IQR / 1.349), clip +/-20"})
    for kind in args.kinds:
        meta, (i0, i1) = build_kind(args, subs, kind, times)
        cache_info[kind] = {"n_trials": int(len(meta)), "window_s": list(KINDS[kind]),
                            "window_samples": [i0, i1], "times": times[i0:i1].tolist()}
        if kind == "words" and not args.no_w2v:
            import gensim.downloader as api
            log("loading word2vec-google-news-300")
            w2v = api.load("word2vec-google-news-300")
            words = meta["word_lower"].to_numpy()
            has = np.array([w in w2v for w in words])
            emb = np.zeros((len(words), 300), dtype=np.float32)
            emb[has] = np.stack([w2v[w] for w in words[has]])
            np.save(os.path.join(args.cache, "words_w2v.npy"), emb)
            meta["has_w2v"] = has
            meta.to_pickle(os.path.join(args.cache, "words_meta.pkl"))
            cache_info["words"]["n_with_w2v"] = int(has.sum())
        with open(info_path, "w") as f:
            json.dump(cache_info, f, indent=2)
    log(f"done -> {args.cache}")


if __name__ == "__main__":
    main()
