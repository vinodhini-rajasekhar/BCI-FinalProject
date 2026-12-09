"""Compare the deep decoders with the per-subject linear baselines.

For each task, every deep run found in <deep-results> (one directory per task x model x embedding,
with fold_0..fold_3) is matched subject by subject with the baseline's summary.json fold scores.
Per subject, scores are averaged over the 4 folds (the same 4 held-out stories for both).

Statistics across subjects:
  * deep vs. baseline: paired Wilcoxon signed-rank test (one-sided, deep > baseline), as planned
    in the proposal, plus the number of subjects where deep > baseline;
  * deep vs. chance: one-sided Wilcoxon of the per-subject scores against the empirical chance
    (baseline permutation null mean, ~0.050 for semantic top-10; 1/39 and 0.5 for the others).

Writes <deep-results>/comparison/{per_subject.csv, summary.csv, comparison.png}.

Usage:
    python deep_decoding/compare.py
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import DEFAULT_BASELINE, DEFAULT_OUT, N_FOLDS

BASELINE_NAME = {"phoneme": "LDA", "voicing": "LDA", "semantic": "ridge"}


def load_baseline(baseline_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(baseline_dir, "sub-*", "summary.json"))):
        s = json.load(open(f))
        for task in ("phoneme", "voicing", "semantic"):
            if task in s:
                rows.append({"subject": s["subject"], "task": task, "model": BASELINE_NAME[task],
                             "score": s[task]["mean"], "n_folds": len(s[task]["fold_scores"]),
                             "null_mean": s[task]["null_mean"]})
    return pd.DataFrame(rows)


def load_deep(deep_dir):
    rows = []
    run_dirs = sorted({os.path.dirname(os.path.dirname(f))
                       for f in glob.glob(os.path.join(deep_dir, "*", "fold_*", "scores.csv"))})
    for run_dir in run_dirs:
        name = os.path.basename(run_dir)
        files = sorted(glob.glob(os.path.join(run_dir, "fold_*", "scores.csv")))
        df = pd.concat([pd.read_csv(f) for f in files])
        task = name.split("_")[0]
        g = df.groupby("subject").agg(score=("score", "mean"), n_folds=("fold", "nunique"),
                                      seen=("seen_in_training", "all")).reset_index()
        g["task"], g["model"] = task, name.split("_", 1)[1]
        rows.append(g)
    return pd.concat(rows) if rows else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", default=DEFAULT_BASELINE)
    ap.add_argument("--deep-results", default=DEFAULT_OUT)
    ap.add_argument("--allow-partial", action="store_true", help="include runs with < 4 folds done")
    args = ap.parse_args()

    base = load_baseline(args.baseline)
    deep = load_deep(args.deep_results)
    if deep.empty:
        raise SystemExit(f"no deep runs in {args.deep_results}")
    if not args.allow_partial:
        partial = deep[deep["n_folds"] < N_FOLDS]["model"].unique()
        if len(partial):
            print(f"skipping runs with < {N_FOLDS} folds (use --allow-partial): {list(partial)}")
            deep = deep[deep["n_folds"] == N_FOLDS]

    out_dir = os.path.join(args.deep_results, "comparison")
    os.makedirs(out_dir, exist_ok=True)
    per_subject = pd.concat([base.drop(columns="null_mean"), deep.drop(columns="seen")])
    per_subject.to_csv(os.path.join(out_dir, "per_subject.csv"), index=False)

    summary = []
    for (task, model), d in deep.groupby(["task", "model"]):
        b = base[base["task"] == task].set_index("subject")
        d = d.set_index("subject")
        common = d.index.intersection(b.index)
        x, xb = d.loc[common, "score"].to_numpy(), b.loc[common, "score"].to_numpy()
        chance = b["null_mean"].mean()
        row = {"task": task, "model": model, "n_subjects": len(common), "n_folds": int(d["n_folds"].min()),
               "deep_mean": x.mean(), "deep_sem": x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan,
               "baseline": BASELINE_NAME[task], "baseline_mean": xb.mean(),
               "diff_mean": (x - xb).mean(), "n_deep_better": int((x > xb).sum()),
               "chance_empirical": chance}
        if len(common) >= 5:
            row["p_wilcoxon_vs_baseline"] = wilcoxon(x, xb, alternative="greater").pvalue
            row["p_wilcoxon_vs_chance"] = wilcoxon(x - chance, alternative="greater").pvalue
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.precision", 4):
        print(summary.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tasks = [t for t in ("phoneme", "voicing", "semantic") if t in set(deep["task"])]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.5 * len(tasks), 4), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        b = base[base["task"] == task].set_index("subject")["score"]
        models = sorted(deep[deep["task"] == task]["model"].unique())
        cols = [b] + [deep[(deep["task"] == task) & (deep["model"] == m)].set_index("subject")["score"]
                      for m in models]
        names = [BASELINE_NAME[task]] + models
        tab = pd.concat(cols, axis=1, keys=names).dropna()
        for _, r in tab.iterrows():
            ax.plot(range(len(names)), r.to_numpy(), color="0.75", lw=0.8, zorder=1)
        ax.scatter(np.repeat(np.arange(len(names))[None], len(tab), 0).ravel(), tab.to_numpy().ravel(),
                   s=10, color="0.4", zorder=2)
        ax.plot(range(len(names)), tab.mean().to_numpy(), "o-", color="black", lw=2, zorder=3, label="mean")
        ax.axhline(base[base["task"] == task]["null_mean"].mean(), ls="--", color="0.3", lw=1, label="chance")
        ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
        ax.set_title(task)
        ax.set_ylabel("top-10 balanced accuracy" if task == "semantic" else "balanced accuracy")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "comparison.png"), dpi=150)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
