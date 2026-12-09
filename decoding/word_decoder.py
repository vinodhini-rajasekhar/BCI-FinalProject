#!/usr/bin/env python3
"""Decode heard words from MEG: ridge regression from sensors to GloVe word embeddings.

This is the semantic baseline of the proposal (linear retrieval, as in d'Ascoli et al. 2024):

1. Features: the 208 MEG sensors from 0 to 0.8 s after word onset, averaged in 50 ms bins
   (208 x 16 = 3,328 features), standardized on the training folds.
2. Target: the 100-d GloVe vector of the word (z-scored per dimension).
3. Cross-validation: leave-one-story-out (4 folds), one ridge per subject. Both sessions of
   the held-out story are in the test set, so no sentence is seen in training. Every word
   therefore gets an out-of-fold prediction, which the dashboard plays back.
4. Retrieval: the predicted vector is compared (cosine) with the 250 most frequent words.
   We report top-10 accuracy, overall and balanced over word types (chance 4%), with a
   permutation test.
5. Averaging: every subject heard the same stories (twice), so the predictions of the same
   word token can be averaged over sessions and subjects. This is the "average predictions
   over repeated words" strategy of the proposal, and the main lever on single-trial noise.
6. Time-resolved decoding: one ridge per 50 ms bin (sensors only), for the dashboard.

Example:

    python decoding/word_decoder.py --epochs-dir /path/to/epochs --subjects 01 02 03 \
        --glove /path/to/glove-wiki-gigaword-100.model --out results/words
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from preprocessing.epoch_meg_masc import load_epochs  # noqa: E402

PUNCT = ".,;:!?\"'"


def bin_features(X, times, tmin, tmax, width):
    """Average X (trials, ch, times) in bins of `width` s in [tmin, tmax) -> (trials, ch, bins), centers."""
    edges = np.round(np.arange(tmin, tmax + 1e-9, width), 4)
    out = [X[:, :, (times >= a - 1e-6) & (times < b - 1e-6)].mean(-1) for a, b in zip(edges[:-1], edges[1:])]
    return np.stack(out, -1).astype(np.float32), (edges[:-1] + edges[1:]) / 2


def loso_ridge(F, Y, stories, alpha):
    """Leave-one-story-out ridge; predictions are centred within each test story."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    P = np.zeros_like(Y)
    for s in np.unique(stories):
        te = stories == s
        sc = StandardScaler().fit(F[~te])
        m = Ridge(alpha=alpha).fit(sc.transform(F[~te]), Y[~te])
        P[te] = m.predict(sc.transform(F[te]))
        P[te] -= P[te].mean(0)
    return P


def retrieval(P, V):
    a = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)
    b = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    S = a @ b.T
    return S, np.argsort(-S, 1)


def topk(order, true_idx, words, k=10):
    hit = (order[:, :k] == true_idx[:, None]).any(1)
    return float(hit.mean()), float(pd.Series(hit).groupby(np.asarray(words)).mean().mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs-dir", required=True)
    p.add_argument("--subjects", nargs="+", default=["01"])
    p.add_argument("--glove", required=True, help="gensim KeyedVectors file (fse/glove-wiki-gigaword-100 on HF)")
    p.add_argument("--vocab-size", type=int, default=250)
    p.add_argument("--alpha", type=float, default=1e4)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--out", default="results/words")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    from gensim.models import KeyedVectors
    kv = KeyedVectors.load(args.glove)
    info = json.loads((Path(args.epochs_dir) / "epochs_info.json").read_text())
    times = np.array(info["times"])

    preds, tpreds, labs = [], [], []
    tcenters = None
    for sub in args.subjects:
        X, lab, _ = load_epochs(args.epochs_dir, "words", subjects=[sub])
        w = lab["word_lower"].astype(str).str.strip(PUNCT).to_numpy()
        keep = np.array([x in kv.key_to_index for x in w])
        X, lab, w = X[keep], lab[keep].reset_index(drop=True), w[keep]
        Xb, tcenters = bin_features(X, times, -0.2, 1.0, 0.05)
        del X
        lab["w"] = w
        lab["token"] = (lab["task"].astype(str) + "_" + lab["sequence_id"].astype(int).astype(str) + "_"
                        + lab["word_index"].astype(int).astype(str) + "_" + lab["w"])
        labs.append(lab)
        E = np.stack([kv[x] for x in w])
        preds.append((E, Xb[:, :, (tcenters > 0) & (tcenters < 0.8)].reshape(len(w), -1), lab["task"].to_numpy()))
        tpreds.append(Xb)
        print(f"sub-{sub}: {len(w)} words", file=sys.stderr)

    E_all = np.concatenate([e for e, _, _ in preds])
    mu, sd = E_all.mean(0), E_all.std(0)
    allw = np.concatenate([lab["w"].to_numpy() for lab in labs])
    vocab = pd.Series(allw).value_counts().index[: args.vocab_size].to_numpy()
    V = (np.stack([kv[x] for x in vocab]) - mu) / sd
    vidx = {x: i for i, x in enumerate(vocab)}

    # -- per-subject ridge, out-of-fold predictions
    P_list = []
    for (E, F, stories), lab in zip(preds, labs):
        P_list.append(loso_ridge(F, (E - mu) / sd, stories, args.alpha))
        print(f"  fitted sub-{lab['subject'].iloc[0]}", file=sys.stderr)
    lab_all = pd.concat(labs, ignore_index=True)
    P_all = np.concatenate(P_list)
    true_all = np.array([vidx.get(x, -1) for x in lab_all["w"]])
    iv = true_all >= 0

    res = {"subjects": args.subjects, "n_trials": int(len(lab_all)), "vocab_size": len(vocab),
           "chance_top10": 10 / len(vocab), "alpha": args.alpha}

    # single trials
    _, order = retrieval(P_all[iv], V)
    res["single_trial_top10"], res["single_trial_top10_balanced"] = topk(order, true_all[iv], lab_all["w"][iv])

    # averaged over every recording of the same word token (sessions x subjects)
    tok = lab_all["token"].to_numpy()
    G = pd.DataFrame(P_all).groupby(tok).mean()
    gw = np.array([t.rsplit("_", 1)[1] for t in G.index])
    gtrue = np.array([vidx.get(x, -1) for x in gw])
    giv = gtrue >= 0
    S_g, order_g = retrieval(G.to_numpy()[giv], V)
    res["group_top10"], res["group_top10_balanced"] = topk(order_g, gtrue[giv], gw[giv])
    perm = []
    for _ in range(args.n_perm):
        sh = rng.permutation(gtrue[giv])
        hit = (order_g[:, :10] == sh[:, None]).any(1)
        perm.append(pd.Series(hit).groupby(vocab[sh]).mean().mean())
    perm = np.array(perm)
    res["group_top10_balanced_perm_mean"] = float(perm.mean())
    res["group_top10_balanced_p"] = float((1 + (perm >= res["group_top10_balanced"]).sum()) / (1 + len(perm)))
    fh = np.isin(gtrue[giv], np.arange(10))
    res["freq_baseline_top10"] = float(fh.mean())
    res["freq_baseline_top10_balanced"] = float(pd.Series(fh).groupby(gw[giv]).mean().mean())

    # accuracy vs. number of recordings averaged (random subsets of the recordings of each token)
    rec = (lab_all["subject"].astype(str) + "_" + lab_all["session"].astype(str)).to_numpy()
    recs = np.unique(rec)
    curve = []
    for n in [1, 2, 4, 8, 12, 16, len(recs)]:
        if n > len(recs):
            continue
        scores = []
        for rep in range(3 if n < len(recs) else 1):
            pick = rng.choice(recs, n, replace=False)
            m = np.isin(rec, pick)
            Gn = pd.DataFrame(P_all[m]).groupby(tok[m]).mean()
            w_n = np.array([t.rsplit("_", 1)[1] for t in Gn.index])
            t_n = np.array([vidx.get(x, -1) for x in w_n])
            _, o = retrieval(Gn.to_numpy()[t_n >= 0], V)
            scores.append(topk(o, t_n[t_n >= 0], w_n[t_n >= 0])[1])
        curve.append({"n_recordings": int(n), "top10_balanced": float(np.mean(scores))})
        print(f"  {n} recordings: {np.mean(scores):.3f}", file=sys.stderr)
    res["averaging_curve"] = curve

    # time-resolved decoding (sensors at one 50 ms bin), group-averaged, Pearson r over dims
    r_t = []
    for b in range(len(tcenters)):
        Pb = np.concatenate([loso_ridge(Xb[:, :, b], (E - mu) / sd, st, args.alpha)
                             for (E, _, st), Xb in zip(preds, tpreds)])
        Gb = pd.DataFrame(Pb).groupby(tok).mean()
        Yb = (np.stack([kv[t.rsplit("_", 1)[1]] for t in Gb.index]) - mu) / sd
        r_t.append(float(np.mean([np.corrcoef(Gb.to_numpy()[:, d], Yb[:, d])[0, 1] for d in range(Yb.shape[1])])))
        print(f"  t={tcenters[b]:+.3f}s r={r_t[-1]:.3f}", file=sys.stderr)
    res["time_curve"] = {"times": [float(t) for t in tcenters], "r": r_t}

    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("time_curve",)}, indent=1))

    # -- predictions table for the dashboard: one row per word token, group-averaged
    S_all, order_all = retrieval(G.to_numpy(), V)
    first = lab_all.drop_duplicates("token").set_index("token").loc[G.index]
    table = pd.DataFrame({
        "token": G.index, "word": first["word"].to_numpy(), "w": gw, "story": first["story"].to_numpy(),
        "task": first["task"].to_numpy(), "sequence_id": first["sequence_id"].to_numpy(),
        "word_index": first["word_index"].to_numpy(), "onset": first["onset"].to_numpy(),
        "in_vocab": gtrue >= 0,
        "rank": [int(np.where(order_all[i] == gtrue[i])[0][0]) if gtrue[i] >= 0 else -1 for i in range(len(gw))],
        "n_recordings": pd.Series(tok).value_counts().loc[G.index].to_numpy(),
        "top10": [";".join(vocab[o[:10]]) for o in order_all],
        "top10_sim": [";".join(f"{S_all[i, j]:.3f}" for j in order_all[i, :10]) for i in range(len(gw))],
    }).sort_values(["task", "onset"])
    table.to_csv(out / "predictions.tsv", sep="\t", index=False)
    (out / "vocab.json").write_text(json.dumps(vocab.tolist()))
    print(f"saved to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
