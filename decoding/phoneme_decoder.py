#!/usr/bin/env python3
"""Decode heard phonemes from MEG: phoneme identity (39 classes), voicing and manner of articulation.

The perceptual half of the proposal, run the same way as the word decoder:

1. Features: 208 MEG sensors, 0-0.5 s after phoneme onset, averaged in 50 ms bins (2,080 features).
2. Classifier: shrinkage LDA (fast and well suited to many correlated sensors), one per subject,
   leave-one-story-out cross-validation, balanced class weights through equal priors.
3. Scores: balanced accuracy (chance 1/39 = 2.6% for identity, 50% for voicing) and ROC AUC for
   voicing, per subject with a label-permutation test, and after averaging the predicted
   probabilities over every recording of the same phoneme token (sessions x subjects).
4. Time-resolved decoding: the same classifiers on one 50 ms bin at a time, -0.2 to 0.6 s.

Phoneme epochs are large (about 4 GB per session), so each recording is read memory-mapped and
reduced to 50 ms bins straight away; the binned features are cached in ``--cache-dir``.

    python decoding/phoneme_decoder.py --epochs-dir /path/to/epochs --subjects 01 02 03 \
        --cache-dir cache/phonemes --out results/phonemes
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EDGES = np.round(np.arange(-0.2, 0.601, 0.05), 3)
CENTERS = (EDGES[:-1] + EDGES[1:]) / 2


def phoneme_epoch_files(epochs_dir, sub):
    return sorted(Path(epochs_dir).glob(f"sub-{sub}/*_phonemes_X.npy"))


def file_metadata(path):
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def cache_metadata(epochs_dir, sub):
    """Fingerprint the epoch files used to build one subject's cached features."""
    files = []
    for f in phoneme_epoch_files(epochs_dir, sub):
        label_file = Path(str(f).replace("_X.npy", "_labels.tsv"))
        files.append({"features": file_metadata(f), "labels": file_metadata(label_file)})
    if not files:
        raise FileNotFoundError(f"no phoneme epoch files for sub-{sub} in {epochs_dir}")
    return {
        "version": 1,
        "subject": str(sub),
        "epochs_dir": str(Path(epochs_dir).resolve()),
        "edges": EDGES.tolist(),
        "files": files,
    }


def cache_matches(path, expected):
    try:
        return json.loads(path.read_text()) == expected
    except (OSError, json.JSONDecodeError):
        return False


def binned_subject(epochs_dir, sub, cache_dir):
    """(phonemes, 208, 16) float16 features from -0.2 to 0.6 s, and the label table, cached."""
    cf = Path(cache_dir) / f"sub-{sub}_F.npy"
    cl = Path(cache_dir) / f"sub-{sub}_labels.tsv"
    cm = Path(cache_dir) / f"sub-{sub}_cache.json"
    expected_cache = cache_metadata(epochs_dir, sub)
    if cf.exists() and cl.exists() and cm.exists() and cache_matches(cm, expected_cache):
        return np.load(cf), pd.read_csv(cl, sep="\t", dtype={"subject": str, "session": str, "task": str})
    info = json.loads((Path(epochs_dir) / "epochs_info.json").read_text())
    T = np.array(info["times"])
    feats, labs = [], []
    for f in phoneme_epoch_files(epochs_dir, sub):
        X = np.load(f, mmap_mode="r")
        out = np.zeros((len(X), X.shape[1], len(CENTERS)), np.float16)
        for i in range(0, len(X), 4000):
            x = np.asarray(X[i:i + 4000], np.float32)
            out[i:i + 4000] = np.stack([x[:, :, (T >= a - 1e-6) & (T < b - 1e-6)].mean(-1)
                                        for a, b in zip(EDGES[:-1], EDGES[1:])], -1)
        feats.append(out)
        labs.append(pd.read_csv(str(f).replace("_X.npy", "_labels.tsv"), sep="\t",
                                dtype={"subject": str, "session": str, "task": str}))
    F, lab = np.concatenate(feats), pd.concat(labs, ignore_index=True)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    np.save(cf, F)
    lab.to_csv(cl, sep="\t", index=False)
    cm.write_text(json.dumps(expected_cache, indent=1))
    return F, lab


def loso_proba(F, y, stories, n_classes):
    """Leave-one-story-out shrinkage LDA with equal class priors -> out-of-fold probabilities."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import StandardScaler
    P = np.full((len(y), n_classes), np.nan)
    for s in np.unique(stories):
        te = stories == s
        present = np.unique(y[~te])
        sc = StandardScaler().fit(F[~te])
        m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                       priors=np.full(len(present), 1 / len(present)))
        m.fit(sc.transform(F[~te]), y[~te])
        P[np.ix_(te, present)] = m.predict_proba(sc.transform(F[te]))
    return np.nan_to_num(P, nan=0.0)


def bacc(y, pred):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y, pred))


def perm_p(y, pred, score, n, rng):
    null = np.array([bacc(rng.permutation(y), pred) for _ in range(n)])
    return float((1 + (null >= score).sum()) / (1 + n)), float(null.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs-dir", required=True)
    p.add_argument("--subjects", nargs="+", default=["01"])
    p.add_argument("--cache-dir", default="cache/phonemes")
    p.add_argument("--n-perm", type=int, default=200)
    p.add_argument("--out", default="results/phonemes")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    from sklearn.metrics import roc_auc_score

    win = (CENTERS > 0) & (CENTERS < 0.5)
    phon_names, manner_names = None, None
    per_sub, tables, curves = [], [], []
    for sub in args.subjects:
        F16, lab = binned_subject(args.epochs_dir, sub, args.cache_dir)
        lab = lab.reset_index(drop=True)
        if phon_names is None:
            phon_names = lab.drop_duplicates("phoneme_id").sort_values("phoneme_id")["phoneme"].tolist()
            manner_names = sorted(lab["manner"].dropna().unique())
        st = lab["task"].to_numpy()
        F = F16[:, :, win].astype(np.float32).reshape(len(lab), -1)
        y_id = lab["phoneme_id"].to_numpy().astype(int)
        y_v = lab["voiced"].to_numpy().astype(int)
        y_m = lab["manner"].map({m: i for i, m in enumerate(manner_names)}).to_numpy().astype(int)
        P_id = loso_proba(F, y_id, st, len(phon_names))
        P_v = loso_proba(F, y_v, st, 2)
        P_m = loso_proba(F, y_m, st, len(manner_names))
        r = {"subject": sub, "n": int(len(lab)),
             "id_bacc": bacc(y_id, P_id.argmax(1)), "voicing_bacc": bacc(y_v, P_v.argmax(1)),
             "voicing_auc": float(roc_auc_score(y_v, P_v[:, 1])), "manner_bacc": bacc(y_m, P_m.argmax(1))}
        r["id_p"], r["id_null"] = perm_p(y_id, P_id.argmax(1), r["id_bacc"], args.n_perm, rng)
        r["voicing_p"], _ = perm_p(y_v, P_v.argmax(1), r["voicing_bacc"], args.n_perm, rng)
        per_sub.append(r)
        print(json.dumps(r), file=sys.stderr)
        # token key: same phoneme of the same word in the same story, across sessions and subjects
        order = lab.groupby(["session", "task", "sequence_id", "word_index"]).cumcount()
        lab["token"] = (lab["task"].astype(str) + "_" + lab["sequence_id"].astype(int).astype(str) + "_"
                        + lab["word_index"].astype(int).astype(str) + "_" + order.astype(str) + "_" + lab["phoneme"])
        tables.append(pd.concat([lab[["token", "phoneme", "phoneme_id", "voiced", "manner", "word", "story", "task",
                                      "sequence_id", "word_index", "onset", "session", "subject"]].reset_index(drop=True),
                                 pd.DataFrame(np.log(P_id + 1e-6), columns=[f"id_{k}" for k in range(len(phon_names))]),
                                 pd.DataFrame({"pv": P_v[:, 1]})], axis=1))
        # time-resolved: voicing AUC and identity balanced accuracy per 50 ms bin
        c = {"auc": [], "id": []}
        for b in range(len(CENTERS)):
            Fb = F16[:, :, b].astype(np.float32)
            c["auc"].append(float(roc_auc_score(y_v, loso_proba(Fb, y_v, st, 2)[:, 1])))
            c["id"].append(bacc(y_id, loso_proba(Fb, y_id, st, len(phon_names)).argmax(1)))
        curves.append(c)
        print(f"  sub-{sub} time curve done", file=sys.stderr)

    # group: average log-probabilities over every recording of the same token
    big = pd.concat(tables, ignore_index=True)
    idc = [f"id_{k}" for k in range(len(phon_names))]
    G = big.groupby("token").agg({**{c: "mean" for c in idc}, "pv": "mean", "phoneme_id": "first", "voiced": "first",
                                  "phoneme": "first", "manner": "first", "word": "first", "story": "first",
                                  "task": "first", "sequence_id": "first", "word_index": "first", "token": "size"})
    G = G.rename(columns={"token": "n_avg"})
    gpred = G[idc].to_numpy().argmax(1)
    res = {"subjects": args.subjects, "phonemes": phon_names, "manners": manner_names,
           "chance_id": 1 / len(phon_names), "per_subject": per_sub,
           "mean_id_bacc": float(np.mean([r["id_bacc"] for r in per_sub])),
           "mean_voicing_bacc": float(np.mean([r["voicing_bacc"] for r in per_sub])),
           "mean_voicing_auc": float(np.mean([r["voicing_auc"] for r in per_sub])),
           "mean_manner_bacc": float(np.mean([r["manner_bacc"] for r in per_sub])),
           "subjects_sig_id": int(sum(r["id_p"] < 0.05 for r in per_sub)),
           "subjects_sig_voicing": int(sum(r["voicing_p"] < 0.05 for r in per_sub)),
           "group_id_bacc": bacc(G["phoneme_id"], gpred),
           "group_voicing_bacc": bacc(G["voiced"], (G["pv"] > 0.5).astype(int)),
           "group_voicing_auc": float(roc_auc_score(G["voiced"], G["pv"])),
           "time_curve": {"times": CENTERS.round(3).tolist(),
                          "voicing_auc": np.mean([c["auc"] for c in curves], 0).tolist(),
                          "id_bacc": np.mean([c["id"] for c in curves], 0).tolist()}}
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(G["phoneme_id"], gpred, labels=range(len(phon_names)), normalize="true")
    res["group_confusion"] = np.round(cm, 4).tolist()
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("time_curve", "group_confusion", "per_subject")}, indent=1))

    top3 = np.argsort(-G[idc].to_numpy(), 1)[:, :3]
    probs = np.exp(G[idc].to_numpy())
    probs /= probs.sum(1, keepdims=True)
    G = G.drop(columns=idc)
    G["pred"] = [phon_names[i] for i in gpred]
    G["top3"] = [";".join(phon_names[i] for i in t) for t in top3]
    G["top3_p"] = [";".join(f"{probs[j, i]:.3f}" for i in t) for j, t in enumerate(top3)]
    G.reset_index().to_csv(out / "predictions.tsv", sep="\t", index=False)
    print(f"saved to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
