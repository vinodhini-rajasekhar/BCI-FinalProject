"""Figures for the write-up from the per-subject linear decoding results.

    python decoding/plot_results.py [--results ~/workspace/meg-masc-epochs/decoding_results] [--out decoding/figures]
                                    [--deep ~/workspace/meg-masc-epochs/deep_results/comparison/per_subject.csv]

fig1_scores          per-subject score vs. its permutation null (95% interval), one panel per decoder
fig2_timeresolved    group time course (mean +/- SEM) for phoneme and semantic, FDR-significant windows marked
fig3_phoneme_recall  per-phoneme recall vs. phoneme frequency (pooled over subjects)
fig4_semantic_folds  semantic score and permutation null per held-out story
fig5_deep_vs_linear  per-subject linear vs. deep decoder scores (needs deep_decoding/compare.py output)

Statistics are printed, and saved to <out>/stats.txt.
"""

import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import fdrcorrection

DECODERS = ["phoneme", "voicing", "semantic"]
TITLE = {"phoneme": "Phoneme identity (39 classes)", "voicing": "Voicing (binary)",
         "semantic": "Word meaning (top-10 of 250)"}
YLABEL = {"phoneme": "Balanced accuracy", "voicing": "Balanced accuracy", "semantic": "Balanced top-10 accuracy"}
COLOR = {"phoneme": "#257de0", "voicing": "#f47230", "semantic": "#00a383"}
GRAY, INK, INK2 = "#9c9c9c", "#191919", "#666666"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
})

LOG = []


def say(msg=""):
    print(msg)
    LOG.append(msg)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def load(results):
    subs = sorted(d for d in glob.glob(os.path.join(results, "sub-*")) if os.path.isdir(d))
    return subs, [json.load(open(os.path.join(s, "summary.json"))) for s in subs]


def fig_scores(subs, S, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    say("== Whole-window decoding (27 subjects)")
    for ax, d in zip(axes, DECODERS):
        score = np.array([s[d]["mean"] for s in S])
        null = np.array([s[d]["null_distribution"] for s in S])
        p = np.array([s[d]["p_value"] for s in S])
        sig, _ = fdrcorrection(p)
        order = np.argsort(score)
        x = np.arange(len(S))
        lo, hi = np.percentile(null, [2.5, 97.5], axis=1)
        ax.vlines(x, lo[order], hi[order], color=GRAY, lw=2.5, alpha=0.6, label="Permutation null (95%)")
        ax.scatter(x[sig[order]], score[order][sig[order]], s=22, color=COLOR[d], zorder=3,
                   label="Observed, p < .05 (FDR)")
        ax.scatter(x[~sig[order]], score[order][~sig[order]], s=22, facecolor="white", edgecolor=COLOR[d],
                   lw=1.2, zorder=3, label="Observed, n.s.")
        ax.set_title(TITLE[d], loc="left")
        ax.set_xlabel("Subjects (sorted by score)")
        ax.set_ylabel(YLABEL[d])
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)

        nm = null.mean(1)
        st = wilcoxon(score, nm, alternative="greater")
        say(f"{d:9s} mean {score.mean():.4f} +/- {score.std(ddof=1) / np.sqrt(len(S)):.4f} SEM "
            f"(range {score.min():.4f}-{score.max():.4f}), null mean {nm.mean():.4f}, "
            f"{100 * (score / nm - 1).mean():.1f}% above null; p<.05 uncorrected {int((p < .05).sum())}/27, "
            f"FDR {int(sig.sum())}/27; group Wilcoxon vs null W={st.statistic:.0f}, p={st.pvalue:.2g}")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=GRAY, lw=2.5, alpha=0.6),
         Line2D([], [], ls="", marker="o", color=INK2),
         Line2D([], [], ls="", marker="o", mfc="white", mec=INK2)]
    lab = ["Permutation null (95% interval)", "Observed, p < .05 (FDR)", "Observed, n.s."]
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, out, "fig1_scores")


def fig_timeresolved(subs, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
    say("\n== Time-resolved decoding (50 ms window, 10 ms steps)")
    for ax, d in zip(axes, ["phoneme", "semantic"]):
        tr = [pd.read_csv(os.path.join(s, f"timeresolved_{d}.csv")) for s in subs]
        t = tr[0]["time"].to_numpy()
        M = np.stack([x["mean"].to_numpy() for x in tr])
        if d == "phoneme":
            ref, ref_label = np.full(len(subs), 1 / 39), "chance (1/39)"
        else:
            # nominal 10/250 is not the semantic chance level; use each subject's pre-onset mean
            ref, ref_label = M[:, t < 0].mean(1), "pre-onset mean"
        p = np.array([wilcoxon(M[:, i] - ref, alternative="greater").pvalue for i in range(len(t))])
        sig, _ = fdrcorrection(p)

        m, se = M.mean(0), M.std(0, ddof=1) / np.sqrt(len(subs))
        ax.fill_between(t, m - se, m + se, color=COLOR[d], alpha=0.25, lw=0)
        ax.plot(t, m, color=COLOR[d], lw=2, label="Mean ± SEM")
        ax.axhline(ref.mean(), color=GRAY, ls="--", lw=1, label=ref_label.capitalize())
        ax.axvline(0, color=INK2, lw=0.8)
        if sig.any():
            ybar = ax.get_ylim()[0]
            ax.scatter(t[sig], np.full(sig.sum(), ybar), marker="s", s=6, color=INK, label="p < .05 (FDR)")
        ax.set_title(TITLE[d], loc="left")
        ax.set_xlabel("Time from onset (s)")
        ax.set_ylabel(YLABEL[d])
        ax.legend(loc="upper right", fontsize=8)

        i = int(np.argmax(m))
        post = (t > 0) & (t < 0.5)
        peaks = t[post][M[:, post].argmax(1)]
        say(f"{d:9s} group peak {m[i]:.4f} at {t[i]:.2f} s (reference {ref.mean():.4f}); "
            f"median per-subject peak latency (0-0.5 s) {np.median(peaks):.2f} s; "
            f"FDR-significant windows: {int(sig.sum())}/{len(t)}"
            + (f", from {t[sig].min():.2f} to {t[sig].max():.2f} s" if sig.any() else ""))
        if d == "phoneme":
            say(f"          pre-onset (t<0) mean {m[t < 0].mean():.4f}, "
                f"significant pre-onset windows {int(sig[t < 0].sum())}/{int((t < 0).sum())}")
    fig.tight_layout()
    save(fig, out, "fig2_timeresolved")


def fig_phoneme_recall(subs, out):
    rec, freq = [], []
    pred_share = []
    for s in subs:
        p = pd.read_csv(os.path.join(s, "predictions_phoneme.csv"), usecols=["true", "pred", "correct"])
        rec.append(p.groupby("true")["correct"].mean())
        freq.append(p["true"].value_counts(normalize=True))
        pred_share.append(p["pred"].value_counts(normalize=True))
    R = pd.concat(rec, axis=1).mean(1)
    F = pd.concat(freq, axis=1).mean(1).reindex(R.index)
    P = pd.concat(pred_share, axis=1).fillna(0).mean(1)

    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.axhline(1 / 39, color=GRAY, ls="--", lw=1, label="Chance (1/39)")
    ax.scatter(100 * F, R, s=24, color=COLOR["phoneme"], zorder=3)
    for ph in R.index:
        if R[ph] > 0.04 or F[ph] > 0.04:
            ax.annotate(ph, (100 * F[ph], R[ph]), xytext=(4, -9 if ph == "l" else 2), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Phoneme frequency (% of trials, log scale)")
    ax.set_ylabel("Recall (mean over subjects)")
    ax.set_title("Per-phoneme recall vs. frequency", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig3_phoneme_recall")

    r = np.corrcoef(np.log(F), R)[0, 1]
    top = R.sort_values(ascending=False)
    say("\n== Phoneme recall (pooled over subjects)")
    say(f"correlation of recall with log frequency r = {r:.2f}")
    say("highest recall: " + ", ".join(f"{k} {v:.3f}" for k, v in top.head(6).items()))
    say(f"phonemes with recall above chance: {int((R > 1 / 39).sum())}/39")
    say("most predicted: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in P.sort_values(ascending=False).head(5).items()))

    v = pd.concat([pd.read_csv(os.path.join(s, "predictions_voicing.csv"), usecols=["true", "pred"]) for s in subs])
    say(f"voicing: {100 * v['true'].mean():.1f}% of trials voiced, {100 * v['pred'].mean():.1f}% predicted voiced")


def fig_semantic_folds(subs, S, out):
    fold_story = (pd.read_csv(os.path.join(subs[0], "predictions_semantic.csv"), usecols=["fold", "story"])
                  .drop_duplicates().set_index("fold")["story"])
    tasks = [fold_story[k] for k in range(4)]
    score = np.array([s["semantic"]["fold_scores"] for s in S])                       # (subj, fold)
    null = np.stack([np.load(os.path.join(s, "null_semantic.npy")) for s in subs])      # (subj, perm, fold)
    nwords = np.array([pd.read_csv(os.path.join(s, "predictions_semantic.csv"), usecols=["fold", "true"])
                       .groupby("fold")["true"].nunique().reindex(range(4)).to_numpy() for s in subs])

    fig, ax = plt.subplots(figsize=(5, 3.4))
    x = np.arange(4)
    jit = np.linspace(-0.12, 0.12, len(subs))
    for k in range(4):
        ax.scatter(k - 0.18 + jit, null.mean(1)[:, k], s=10, color=GRAY, alpha=0.8,
                   label="Permutation null mean" if k == 0 else None)
        ax.scatter(k + 0.18 + jit, score[:, k], s=10, color=COLOR["semantic"],
                   label="Observed" if k == 0 else None)
    ax.axhline(10 / 250, color=INK2, ls=":", lw=1, label="Nominal chance (10/250)")
    ax.set_xticks(x, [f"{t}\n({int(np.median(nwords[:, k]))} words)" for k, t in enumerate(tasks)])
    ax.set_ylabel(YLABEL["semantic"])
    ax.set_title("Semantic decoding by held-out story", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out, "fig4_semantic_folds")

    say("\n== Semantic decoding by held-out story (fold)")
    for k, t in enumerate(tasks):
        say(f"{t}: observed {score[:, k].mean():.4f}, null {null.mean(1)[:, k].mean():.4f}, "
            f"median vocabulary words present {int(np.median(nwords[:, k]))}/250")
    alphas = {a for s in S for a in s["semantic"].get("ridge_alpha_per_fold", [])}
    say(f"ridge alpha chosen: {sorted(alphas)}")


DEEP_ORDER = {
    "phoneme": [("LDA", "Linear\n(LDA)"), ("eegnet", "EEGNet"), ("cnntransformer", "CNN–\nTransformer")],
    "voicing": [("LDA", "Linear\n(LDA)"), ("eegnet", "EEGNet"), ("cnntransformer", "CNN–\nTransformer")],
    "semantic": [("ridge", "Linear\n(ridge)"), ("eegnet_w2v", "EEGNet\nword2vec"), ("eegnet_lm", "EEGNet\nGPT-2"),
                 ("cnntransformer_w2v", "CNN–Tr.\nword2vec"), ("cnntransformer_lm", "CNN–Tr.\nGPT-2")],
}


def fig_deep_vs_linear(S, deep_csv, out):
    d = pd.read_csv(deep_csv)
    chance = {"phoneme": (np.mean([s["phoneme"]["null_mean"] for s in S]), "Permutation null"),
              "voicing": (0.5, "Chance (0.5)"),
              "semantic": (np.mean([s["semantic"]["null_mean"] for s in S]), "Permutation null")}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"width_ratios": [3, 3, 5]})
    say("\n== Deep vs. linear (mean over 4 folds per subject; paired one-sided Wilcoxon vs. linear)")
    for ax, task in zip(axes, DECODERS):
        order = DEEP_ORDER[task]
        wide = d[d.task == task].pivot(index="subject", columns="model", values="score")[[m for m, _ in order]]
        x = np.arange(len(order))
        for _, row in wide.iterrows():
            ax.plot(x, row.to_numpy(), color=GRAY, lw=0.6, alpha=0.45, zorder=1)
        m, se = wide.mean(), wide.std(ddof=1) / np.sqrt(len(wide))
        ax.errorbar(x, m, yerr=se, color=COLOR[task], lw=2, marker="o", ms=7, capsize=3, zorder=3,
                    label="Mean ± SEM")
        ax.axhline(chance[task][0], color=INK2, ls="--", lw=1)
        ax.set_xticks(x, [lab for _, lab in order])
        ax.set_xlim(-0.4, len(order) - 0.6)
        ax.grid(axis="x", visible=False)
        ax.set_title(TITLE[task], loc="left")
        ax.set_ylabel(YLABEL[task])

        base = wide[order[0][0]]
        for mdl, lab in order[1:]:
            st = wilcoxon(wide[mdl], base, alternative="greater")
            say(f"{task:9s} {lab.replace(chr(10), ' '):22s} {wide[mdl].mean():.4f} vs linear {base.mean():.4f} "
                f"({100 * (wide[mdl].mean() / base.mean() - 1):+.1f}%), better in {int((wide[mdl] > base).sum())}/"
                f"{len(wide)}, p={st.pvalue:.2g}")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=GRAY, lw=0.8), Line2D([], [], color=INK2, lw=2, marker="o"),
         Line2D([], [], color=INK2, ls="--", lw=1)]
    lab = ["Individual subjects", "Mean ± SEM", "Chance (permutation null; 0.5 for voicing)"]
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, out, "fig5_deep_vs_linear")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.expanduser("~/workspace/meg-masc-epochs/decoding_results"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    ap.add_argument("--deep", default=os.path.expanduser(
        "~/workspace/meg-masc-epochs/deep_results/comparison/per_subject.csv"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    subs, S = load(args.results)
    fig_scores(subs, S, args.out)
    fig_timeresolved(subs, args.out)
    fig_phoneme_recall(subs, args.out)
    fig_semantic_folds(subs, S, args.out)
    if os.path.exists(args.deep):
        fig_deep_vs_linear(S, args.deep, args.out)
    else:
        print(f"skipping fig5: {args.deep} not found (run deep_decoding/compare.py first)")
    with open(os.path.join(args.out, "stats.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    print(f"\nfigures and stats.txt in {args.out}")


if __name__ == "__main__":
    main()
