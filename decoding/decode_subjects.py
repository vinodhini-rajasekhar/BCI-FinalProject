"""Phoneme, voicing and semantic decoding for every MEG-MASC subject.

Script version of decoding/playground.ipynb. Methods are the notebook's:

Phonemes / voicing (phoneme-onset epochs)
    0-0.5 s after onset, averaged into 50 ms bins (10 bins x 208 sensors = 2080 features).
    StandardScaler + LDA(solver='lsqr', shrinkage='auto').
    4-fold GroupKFold grouped by story (`task`), so both sessions of a story stay on one side.
    Scored with balanced accuracy. Phoneme = 39 classes (`phoneme`), voicing = `voiced` (0/1).

Semantics (word-onset epochs)
    0-1.0 s after onset, 50 ms bins (20 bins x 208 = 4160 features), words with a word2vec vector.
    StandardScaler + RidgeCV(alphas=logspace(2, 6, 9)) predicting the 300-d word2vec vector.
    Same 4 story folds. Test trials are restricted to the 250 most frequent words; predictions are
    ranked against those 250 words by cosine similarity and scored with balanced top-10 accuracy
    (top-10 hit rate per word, averaged over words).

Permutation tests
    Labels (phoneme, voicing) or embedding rows (semantic) are shuffled across all trials, the same
    cross-validation is rerun, and p = (#{null mean >= observed mean} + 1) / (n_perm + 1).

Time-resolved decoding
    The same classifiers and folds, applied to the 208 sensors averaged over a sliding 50 ms window
    (default step 10 ms = 1 sample, across the whole -0.5..1.0 s epoch).

Outputs go to <data_dir>/decoding_results/sub-XX/ (see decoding/README.md).

Usage:
    python decoding/decode_subjects.py                       # all subjects
    python decoding/decode_subjects.py --subjects 01 02 --n-perm 100 --n-jobs 8
"""

import argparse
import datetime
import glob
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import RidgeCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA = os.path.join(os.environ["HOME"], "workspace", "meg-masc-epochs")

N_FOLDS = 4
BIN_MS = 50
PHONEME_WIN = (0.0, 0.5)
WORD_WIN = (0.0, 1.0)
RIDGE_ALPHAS = np.logspace(2, 6, 9)
N_VOCAB = 250
TOP_K = 10
META_COLS = ["story", "session", "task", "onset"]


# --------------------------------------------------------------------------- models

def make_lda():
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def make_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))


# --------------------------------------------------------------------------- data

def load_recordings(data_dir, sub, kind):
    """Concatenate all recordings of one subject (sorted by session, task), as in the notebook."""
    x_files = sorted(glob.glob(os.path.join(data_dir, sub, f"{sub}_ses-*_task-*_{kind}_X.npy")))
    if not x_files:
        raise FileNotFoundError(f"no {kind} files for {sub} in {data_dir}")
    X_inp, y_inp = [], []
    for xf in x_files:
        x_i = np.load(xf)
        y_i = pd.read_csv(xf.replace("_X.npy", "_labels.tsv"), sep="\t", header=0)
        assert len(x_i) == len(y_i), f"Mismatch in lengths: {len(x_i)} vs {len(y_i)} ({xf})"
        y_i["recording_trial"] = np.arange(len(y_i))
        X_inp.append(x_i)
        y_inp.append(y_i)
    X = np.concatenate(X_inp, axis=0)
    labels = pd.concat(y_inp, ignore_index=True)
    return X, labels, [os.path.basename(f) for f in x_files]


def window_indices(times, tmin, tmax):
    """Sample indices [i0, i1) covering tmin <= t < tmax (0-0.5 s -> 50:100 at 100 Hz)."""
    i0 = int(np.argmin(np.abs(times - tmin)))
    i1 = int(np.argmin(np.abs(times - tmax)))
    return i0, i1


def binned_features(X, i0, i1, bin_samples):
    n, n_ch, _ = X.shape
    n_bins = (i1 - i0) // bin_samples
    assert n_bins * bin_samples == i1 - i0, "window is not a whole number of bins"
    X_bin = X[:, :, i0:i1].reshape(n, n_ch, n_bins, bin_samples).mean(axis=3)
    return X_bin.reshape(n, -1)


def sliding_starts(n_times, win, step):
    return np.arange(0, n_times - win + 1, step)


# --------------------------------------------------------------------------- classification

def cv_classify(X, y, folds, return_pred=False):
    """Balanced accuracy per fold (equivalent to cross_val_score with GroupKFold)."""
    scores = []
    pred = np.empty(len(y), dtype=y.dtype) if return_pred else None
    fold_id = np.full(len(y), -1) if return_pred else None
    for k, (train, test) in enumerate(folds):
        clf = clone(make_lda()).fit(X[train], y[train])
        p = clf.predict(X[test])
        scores.append(balanced_accuracy_score(y[test], p))
        if return_pred:
            pred[test] = p
            fold_id[test] = k
    scores = np.array(scores)
    return (scores, pred, fold_id) if return_pred else scores


def _perm_classify(X, y, folds, seed):
    rng = np.random.default_rng(seed)
    return cv_classify(X, rng.permutation(y), folds)


def _window_classify(X, s, win, y, folds):
    return cv_classify(X[:, :, s:s + win].mean(axis=2), y, folds)


# --------------------------------------------------------------------------- semantics

def decode_words(X, Y, y_w, vocab, vocab_emb, folds, return_pred=False):
    """Notebook's decode_words: RidgeCV -> cosine ranking over vocab -> balanced top-10 accuracy."""
    scores, alphas, rows = [], [], []
    for k, (train, test) in enumerate(folds):
        reg = clone(make_ridge()).fit(X[train], Y[train])
        alphas.append(float(reg[-1].alpha_))

        test = test[np.isin(y_w[test], vocab)]
        pred = reg.predict(X[test])
        pred = pred / np.linalg.norm(pred, axis=1, keepdims=True)

        sim = pred @ vocab_emb.T
        order = np.argsort(sim, axis=1)[:, ::-1]
        top = order[:, :TOP_K]
        true_idx = np.array([np.where(vocab == w)[0][0] for w in y_w[test]])
        hit = (top == true_idx[:, None]).any(axis=1)

        scores.append(np.mean([hit[y_w[test] == w].mean() for w in np.unique(y_w[test])]))
        if return_pred:
            rank = np.argmax(order == true_idx[:, None], axis=1) + 1
            rows.append(dict(idx=test, fold=np.full(len(test), k), top=top, hit=hit, rank=rank,
                             sim_true=sim[np.arange(len(test)), true_idx]))
    scores = np.array(scores)
    return (scores, np.array(alphas), rows) if return_pred else (scores, np.array(alphas))


def _perm_words(X, Y, y_w, vocab, vocab_emb, folds, seed):
    rng = np.random.default_rng(seed)
    return decode_words(X, Y[rng.permutation(len(Y))], y_w, vocab, vocab_emb, folds)[0]


def _window_words(X, s, win, Y, y_w, vocab, vocab_emb, folds):
    return decode_words(X[:, :, s:s + win].mean(axis=2), Y, y_w, vocab, vocab_emb, folds)


# --------------------------------------------------------------------------- helpers

def p_value(null, observed):
    """null: (n_perm, n_folds) or (n_perm,); compared on the mean over folds, as in the notebook."""
    null_mean = null.mean(axis=1) if null.ndim == 2 else null
    return float((np.sum(null_mean >= observed) + 1) / (len(null_mean) + 1))


def summarize(scores, null, chance, n_trials, extra=None):
    null_mean = null.mean(axis=1)
    out = {
        "fold_scores": scores.tolist(),
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "chance": float(chance),
        "p_value": p_value(null, scores.mean()) if len(null) else None,
        "n_perm": int(len(null)),
        "null_mean": float(null_mean.mean()) if len(null) else None,
        "null_std": float(null_mean.std()) if len(null) else None,
        "null_distribution": null_mean.tolist(),
        "n_trials": int(n_trials),
    }
    if extra:
        out.update(extra)
    return out


def timeresolved_frame(times, starts, win, fold_scores, chance, alphas=None):
    fold_scores = np.asarray(fold_scores)
    df = pd.DataFrame({
        "t_start": times[starts],
        "t_end": times[starts + win - 1],
        "time": (times[starts] + times[starts + win - 1]) / 2,
    })
    for k in range(fold_scores.shape[1]):
        df[f"fold_{k}"] = fold_scores[:, k]
    df["mean"] = fold_scores.mean(axis=1)
    df["std"] = fold_scores.std(axis=1)
    df["chance"] = chance
    if alphas is not None:
        for k in range(alphas.shape[1]):
            df[f"alpha_fold_{k}"] = alphas[:, k]
    return df


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------------- per subject

def run_phonemes(args, sub, info, out_dir, settings, summary):
    times = np.asarray(info["times"])
    bin_samples = int(round(BIN_MS / 1000 * info["sfreq"]))
    X, labels, files = load_recordings(args.data_dir, sub, "phonemes")
    log(f"{sub} phonemes: X {X.shape} from {len(files)} recordings")

    i0, i1 = window_indices(times, *PHONEME_WIN)
    X_feat = binned_features(X, i0, i1, bin_samples)
    groups = labels["task"].to_numpy()
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X_feat, groups=groups))
    starts = sliding_starts(len(times), bin_samples, args.tr_step)

    settings["phonemes"] = {
        "files": files,
        "n_recordings": len(files),
        "n_trials": int(len(labels)),
        "window_s": list(PHONEME_WIN),
        "window_samples": [i0, i1],
        "bin_ms": BIN_MS,
        "bin_samples": bin_samples,
        "n_bins": (i1 - i0) // bin_samples,
        "n_features": int(X_feat.shape[1]),
        "fold_test_tasks": [sorted(np.unique(groups[te]).tolist()) for _, te in folds],
    }

    targets = {"phoneme": labels["phoneme"].to_numpy(), "voicing": labels["voiced"].to_numpy()}
    seed_offsets = {"phoneme": 1, "voicing": 2}
    for name, y in targets.items():
        if name not in args.decoders:
            continue
        classes = np.unique(y)
        chance = 1 / len(classes)

        t0 = time.time()
        scores, pred, fold_id = cv_classify(X_feat, y, folds, return_pred=True)
        log(f"{sub} {name}: balanced acc {scores.mean():.4f} +/- {scores.std():.4f} "
            f"(chance {chance:.4f}) [{time.time() - t0:.0f} s]")

        pred_df = pd.DataFrame({"trial_index": np.arange(len(y)), "fold": fold_id,
                                "true": y, "pred": pred, "correct": y == pred})
        pred_df = pd.concat([pred_df, labels[META_COLS + ["recording_trial", "phoneme", "word", "position"]]
                             .reset_index(drop=True)], axis=1)
        pred_df.to_csv(os.path.join(out_dir, f"predictions_{name}.csv"), index=False)

        t0 = time.time()
        seeds = np.random.SeedSequence([args.seed, seed_offsets[name]]).generate_state(args.n_perm)
        null = Parallel(n_jobs=args.n_jobs)(
            delayed(_perm_classify)(X_feat, y, folds, int(s)) for s in seeds)
        null = np.array(null).reshape(args.n_perm, N_FOLDS)
        np.save(os.path.join(out_dir, f"null_{name}.npy"), null)
        summary[name] = summarize(scores, null, chance, len(y),
                                  {"n_classes": int(len(classes)), "classes": classes.tolist(),
                                   "metric": "balanced_accuracy"})
        log(f"{sub} {name}: p = {summary[name]['p_value']:.4f} ({args.n_perm} perms, "
            f"{time.time() - t0:.0f} s)")

        if args.no_timeresolved:
            continue
        t0 = time.time()
        tr = Parallel(n_jobs=args.n_jobs)(
            delayed(_window_classify)(X, s, bin_samples, y, folds) for s in starts)
        df = timeresolved_frame(times, starts, bin_samples, tr, chance)
        df.to_csv(os.path.join(out_dir, f"timeresolved_{name}.csv"), index=False)
        log(f"{sub} {name}: time-resolved peak {df['mean'].max():.4f} at {df['time'][df['mean'].idxmax()]:.3f} s "
            f"[{time.time() - t0:.0f} s]")

    settings["timeresolved"] = {"window_ms": BIN_MS, "window_samples": bin_samples,
                                "step_samples": args.tr_step, "step_ms": args.tr_step * 1000 / info["sfreq"],
                                "time_column": "window center (s)",
                                "range_s": [float(times[0]), float(times[-1])],
                                "features": "208 sensors averaged over the window"}


def run_semantic(args, sub, info, out_dir, settings, summary, w2v):
    times = np.asarray(info["times"])
    bin_samples = int(round(BIN_MS / 1000 * info["sfreq"]))
    X_w, labels_w, files = load_recordings(args.data_dir, sub, "words")
    log(f"{sub} words: X {X_w.shape} from {len(files)} recordings")

    i0, i1 = window_indices(times, *WORD_WIN)
    y_word = labels_w["word_lower"].to_numpy()
    has_emb = np.array([w in w2v for w in y_word])
    keep = np.where(has_emb)[0]

    X_feat_w = binned_features(X_w, i0, i1, bin_samples)[has_emb]
    y_w = y_word[has_emb]
    stories_w = labels_w["task"].to_numpy()[has_emb]
    Y_emb = np.stack([w2v[w] for w in y_w])

    uniq_e, counts_e = np.unique(y_w, return_counts=True)
    order = np.argsort(counts_e)[::-1][:N_VOCAB]
    vocab = uniq_e[order]
    vocab_counts = counts_e[order]
    vocab_emb = np.stack([w2v[w] for w in vocab])
    vocab_emb = vocab_emb / np.linalg.norm(vocab_emb, axis=1, keepdims=True)
    chance = TOP_K / len(vocab)

    folds = list(GroupKFold(n_splits=N_FOLDS).split(X_feat_w, Y_emb, stories_w))
    n_test = int(np.isin(y_w, vocab).sum())

    pd.DataFrame({"rank": np.arange(1, len(vocab) + 1), "word": vocab, "count": vocab_counts}) \
        .to_csv(os.path.join(out_dir, "vocab.csv"), index=False)
    settings["semantic"] = {
        "files": files,
        "n_recordings": len(files),
        "n_trials_total": int(len(labels_w)),
        "n_trials_with_embedding": int(has_emb.sum()),
        "n_test_trials_in_vocab": n_test,
        "window_s": list(WORD_WIN),
        "window_samples": [i0, i1],
        "bin_ms": BIN_MS,
        "bin_samples": bin_samples,
        "n_bins": (i1 - i0) // bin_samples,
        "n_features": int(X_feat_w.shape[1]),
        "embedding": "word2vec-google-news-300 (gensim), lookup on word_lower",
        "n_vocab": int(len(vocab)),
        "top_k": TOP_K,
        "vocab": vocab.tolist(),
        "fold_test_tasks": [sorted(np.unique(stories_w[te]).tolist()) for _, te in folds],
    }
    if "semantic" not in args.decoders:
        return

    t0 = time.time()
    scores, alphas, rows = decode_words(X_feat_w, Y_emb, y_w, vocab, vocab_emb, folds, return_pred=True)
    log(f"{sub} semantic: balanced top-{TOP_K} {scores.mean():.4f} +/- {scores.std():.4f} "
        f"(chance {chance:.4f}), alphas {alphas.tolist()} [{time.time() - t0:.0f} s]")
    settings["semantic"]["ridge_alpha_per_fold"] = alphas.tolist()

    parts = []
    for r in rows:
        trial = keep[r["idx"]]
        d = pd.DataFrame({"trial_index": trial, "fold": r["fold"], "true": y_w[r["idx"]],
                          "hit_top10": r["hit"], "rank_true": r["rank"], "cos_true": r["sim_true"]})
        for j in range(TOP_K):
            d[f"top{j + 1}"] = vocab[r["top"][:, j]]
        d["top10"] = [";".join(vocab[t]) for t in r["top"]]
        d = pd.concat([d, labels_w.iloc[trial][META_COLS + ["recording_trial", "word"]]
                       .reset_index(drop=True)], axis=1)
        parts.append(d)
    pd.concat(parts).sort_values("trial_index").to_csv(
        os.path.join(out_dir, "predictions_semantic.csv"), index=False)

    t0 = time.time()
    seeds = np.random.SeedSequence([args.seed, 3]).generate_state(args.n_perm)
    null = Parallel(n_jobs=args.n_jobs)(
        delayed(_perm_words)(X_feat_w, Y_emb, y_w, vocab, vocab_emb, folds, int(s)) for s in seeds)
    null = np.array(null).reshape(args.n_perm, N_FOLDS)
    np.save(os.path.join(out_dir, "null_semantic.npy"), null)
    summary["semantic"] = summarize(scores, null, chance, n_test,
                                    {"metric": f"balanced_top{TOP_K}_accuracy", "n_vocab": int(len(vocab)),
                                     "ridge_alpha_per_fold": alphas.tolist()})
    log(f"{sub} semantic: p = {summary['semantic']['p_value']:.4f} ({args.n_perm} perms, "
        f"{time.time() - t0:.0f} s)")

    if args.no_timeresolved:
        return
    t0 = time.time()
    X_w = X_w[has_emb]
    starts = sliding_starts(len(times), bin_samples, args.tr_step)
    tr = Parallel(n_jobs=args.n_jobs)(
        delayed(_window_words)(X_w, s, bin_samples, Y_emb, y_w, vocab, vocab_emb, folds)
        for s in starts)
    df = timeresolved_frame(times, starts, bin_samples, [t[0] for t in tr], chance,
                            alphas=np.array([t[1] for t in tr]))
    df.to_csv(os.path.join(out_dir, "timeresolved_semantic.csv"), index=False)
    log(f"{sub} semantic: time-resolved peak {df['mean'].max():.4f} at {df['time'][df['mean'].idxmax()]:.3f} s "
        f"[{time.time() - t0:.0f} s]")


def run_subject(args, sub, info, w2v):
    out_dir = os.path.join(args.out, sub)
    if args.skip_existing and os.path.exists(os.path.join(out_dir, "summary.json")):
        log(f"{sub}: summary.json exists, skipping")
        return
    os.makedirs(out_dir, exist_ok=True)

    settings = {
        "subject": sub,
        "data_dir": args.data_dir,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "sfreq": info["sfreq"],
        "epoch_times_s": [float(info["times"][0]), float(info["times"][-1])],
        "n_channels": len(info["ch_names"]),
        "cv": {"type": "GroupKFold", "n_splits": N_FOLDS, "groups": "task (story)", "shuffle": False},
        "classifier": "StandardScaler + LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto')",
        "regressor": "StandardScaler + RidgeCV(alphas=logspace(2, 6, 9))",
        "ridge_alphas_grid": RIDGE_ALPHAS.tolist(),
        "permutation": {"n_perm": args.n_perm, "seed": args.seed,
                        "phoneme_voicing": "labels shuffled across all trials",
                        "semantic": "embedding rows shuffled across all trials",
                        "p_value": "(#{mean null >= mean observed} + 1) / (n_perm + 1)"},
        "decoders": args.decoders,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
    summary = {"subject": sub}

    t0 = time.time()
    if {"phoneme", "voicing"} & set(args.decoders):
        run_phonemes(args, sub, info, out_dir, settings, summary)
    if "semantic" in args.decoders:
        run_semantic(args, sub, info, out_dir, settings, summary, w2v)

    with open(os.path.join(out_dir, "settings.json"), "w") as f:
        json.dump(settings, f, indent=2)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    log(f"{sub}: done in {(time.time() - t0) / 60:.1f} min -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--out", default=None, help="default: <data-dir>/decoding_results")
    ap.add_argument("--subjects", nargs="*", default=None, help="e.g. 01 02 (default: all sub-* in data-dir)")
    ap.add_argument("--decoders", nargs="*", default=["phoneme", "voicing", "semantic"],
                    choices=["phoneme", "voicing", "semantic"])
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tr-step", type=int, default=1, help="time-resolved step in samples (1 = 10 ms)")
    ap.add_argument("--no-timeresolved", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    args.out = args.out or os.path.join(args.data_dir, "decoding_results")

    with open(os.path.join(args.data_dir, "epochs_info.json")) as f:
        info = json.load(f)

    if args.subjects:
        subs = [s if s.startswith("sub-") else f"sub-{int(s):02d}" for s in args.subjects]
    else:
        subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(args.data_dir, "sub-*")))

    w2v = None
    if "semantic" in args.decoders:
        import gensim.downloader as api
        log("loading word2vec-google-news-300")
        w2v = api.load("word2vec-google-news-300")

    os.makedirs(args.out, exist_ok=True)
    log(f"subjects: {subs}; output: {args.out}")
    for sub in subs:
        run_subject(args, sub, info, w2v)


if __name__ == "__main__":
    main()
