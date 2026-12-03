#!/usr/bin/env python3
"""Sanity-check epoched MEG-MASC data with time-resolved linear decoding.

This repeats the validation in the MEG-MASC paper (Gwilliams et al., 2023): a
StandardScaler + LinearDiscriminantAnalysis classifier is trained on the 208 sensors
at each time point separately, and scored with cross-validation. If the labels and
the brain data line up, decoding rises above chance shortly after onset
(around 0.1 s) and stays near chance before it.

Two targets:

* phonemes: voiced vs. voiceless (``voiced`` column)
* words:    frequent vs. rare words, a median split of log word frequency counted
            in the four stories (a stand-in for the paper's ``wordfreq`` measure)

Score: ROC AUC (chance = 0.5). Folds are split by sentence (``sequence_id``), so
trials from one sentence are never in both training and test sets.

Example (on the cluster, about 10 minutes):

    srun -p compsci --mem=32G --time=1:00:00 ~/venvs/bci/bin/python \\
        preprocessing/check_decoding.py /usr/project/xtmp/$USER/meg-masc/derivatives/epochs \\
        --subject 01 --session 0
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.epoch_meg_masc import load_epochs  # noqa: E402


def word_frequency_target(labels):
    """1 for words more frequent than the median (log count within the stories), else 0."""
    counts = labels["word_lower"].map(labels["word_lower"].value_counts())
    logf = np.log(counts.to_numpy())
    return (logf > np.median(logf)).astype(int)


def decode_over_time(X, y, groups, n_splits, seed=0):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cv = GroupKFold(n_splits=n_splits)
    folds = list(cv.split(X[:, :, 0], y, groups))
    scores = np.zeros(X.shape[2])
    for t in range(X.shape[2]):
        Xt = np.ascontiguousarray(X[:, :, t], dtype=np.float64)
        proba = np.zeros(len(y))
        for train, test in folds:
            model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
            model.fit(Xt[train], y[train])
            proba[test] = model.predict_proba(Xt[test])[:, 1]
        scores[t] = roc_auc_score(y, proba)
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("epochs_dir", help="folder written by epoch_meg_masc.py")
    p.add_argument("--subject", default="01")
    p.add_argument("--session", default=None, help="0 or 1 (default: both)")
    p.add_argument("--max-trials", type=int, default=20000,
                   help="random subsample per target to keep it fast (default: %(default)s)")
    p.add_argument("--out", default=None, help="where to save the plot and CSV "
                                               "(default: <epochs_dir>/decoding_check)")
    args = p.parse_args()
    out = Path(args.out or Path(args.epochs_dir) / "decoding_check")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    sessions = [args.session] if args.session else None

    results = {}
    for kind, target in (("phonemes", "voiced"), ("words", "frequent")):
        X, labels, info = load_epochs(args.epochs_dir, kind, subjects=[args.subject],
                                      sessions=sessions)
        y = (labels["voiced"].to_numpy().astype(int) if kind == "phonemes"
             else word_frequency_target(labels))
        groups = (labels["task"].astype(str) + "_" + labels["session"].astype(str) + "_"
                  + labels["sequence_id"].astype(str)).to_numpy()
        if len(y) > args.max_trials:
            keep = np.sort(rng.choice(len(y), args.max_trials, replace=False))
            X, y, groups = X[keep], y[keep], groups[keep]
        n_splits = min(5, len(np.unique(groups)))
        print(f"{kind}: decoding '{target}' from {X.shape[0]} trials "
              f"({y.mean():.0%} positive), {n_splits}-fold by sentence ...", file=sys.stderr)
        times = np.array(info["times"])
        results[kind] = decode_over_time(X, y, groups, n_splits)
        del X

    df = pd.DataFrame({"time": times, **{f"auc_{k}": v for k, v in results.items()}})
    df.to_csv(out / f"sub-{args.subject}_decoding.csv", index=False)

    for kind, scores in results.items():
        pre = scores[(times >= -0.2) & (times < 0)].mean()
        post = (times > 0) & (times <= 0.6)
        best = np.argmax(np.where(post, scores, -np.inf))
        print(f"\n{kind}: AUC before onset (mean -0.2-0 s) {pre:.3f}, "
              f"best after onset {scores[best]:.3f} at {times[best]:.2f} s")
        print(" ".join(f"{t:+.2f}:{s:.3f}" for t, s in zip(times[::5], scores[::5])))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for kind, scores in results.items():
        ax.plot(times, scores, label=f"{kind} ({'voicing' if kind == 'phonemes' else 'word frequency'})")
    ax.axhline(0.5, color="k", lw=0.8, ls="--", label="chance")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set(xlabel="time from onset (s)", ylabel="ROC AUC", title=f"Decoding check, sub-{args.subject}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"sub-{args.subject}_decoding.png", dpi=120)
    print(f"\nSaved {out / f'sub-{args.subject}_decoding.png'} and the CSV", file=sys.stderr)


if __name__ == "__main__":
    main()
