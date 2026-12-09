#!/usr/bin/env python3
"""Package one story for the dashboard: decoded words plus the MEG signals behind each word.

Reads the decoder output (``decoding/word_decoder.py``: predictions.tsv, metrics.json) and the
word epochs, and writes ``bundle.npz`` + ``bundle.json``:

* ``evoked``: for each word token of the story, the MEG averaged over every recording of that
  token (subjects x sessions), float16, (words, 208, times) in femtotesla;
* ``single``: the same words in one recording (first subject, session 0), to show single-trial noise;
* sensor 2D positions for topographic maps, taken from a MEG-MASC recording (same KIT system).

Example:

    python dashboard/build_bundle.py --epochs-dir /path/to/epochs --results results/words \
        --sample-fif dataset/MEG-MASC_sample/sub-01_ses-0_task-0_crop-22s-42s_meg.fif --task 0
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs-dir", required=True)
    p.add_argument("--results", default="results/words")
    p.add_argument("--sample-fif", required=True)
    p.add_argument("--task", default="0", help="story: 0 lw1, 1 cable_spool_fort, 2 easy_money, 3 the_black_willow")
    p.add_argument("--phoneme-results", default=None, help="output of decoding/phoneme_decoder.py (optional)")
    p.add_argument("--out", default=None, help="default: <results>/dashboard")
    args = p.parse_args()
    res = Path(args.results)
    out = Path(args.out or res / "dashboard")
    out.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(res / "predictions.tsv", sep="\t", dtype={"task": str})
    pred = pred[pred["task"].astype(str) == str(args.task)].sort_values("onset").reset_index(drop=True)
    metrics = json.loads((res / "metrics.json").read_text())
    subjects = metrics["subjects"]
    index = {t: i for i, t in enumerate(pred["token"])}

    info = None
    acc = None
    count = np.zeros(len(pred))
    single = None
    for sub in subjects:
        X, lab, info = load_epochs(args.epochs_dir, "words", subjects=[sub], tasks=[str(args.task)])
        w = lab["word_lower"].astype(str).str.strip(PUNCT)
        tok = (lab["task"].astype(str) + "_" + lab["sequence_id"].astype(int).astype(str) + "_"
               + lab["word_index"].astype(int).astype(str) + "_" + w).to_numpy()
        rows = np.array([index.get(t, -1) for t in tok])
        ok = rows >= 0
        if acc is None:
            acc = np.zeros((len(pred),) + X.shape[1:], np.float64)
        np.add.at(acc, rows[ok], X[ok])
        np.add.at(count, rows[ok], 1)
        if single is None:
            s0 = (lab["session"].astype(str).to_numpy() == "0") & ok
            single = np.zeros((len(pred),) + X.shape[1:], np.float32)
            single[rows[s0]] = X[s0]
        print(f"sub-{sub}: {ok.sum()} epochs", file=sys.stderr)
        del X
    evoked = (acc / np.maximum(count, 1)[:, None, None]).astype(np.float16)

    import mne
    from mne.channels.layout import _find_topomap_coords
    raw = mne.io.read_raw(args.sample_fif, verbose=False).pick("meg")
    xy = _find_topomap_coords(raw.info, picks="all")

    np.savez_compressed(out / "bundle.npz", evoked=evoked, single=single.astype(np.float16), sensor_xy=xy)
    meta = {"times": info["times"], "ch_names": info["ch_names"], "story": pred["story"].iloc[0],
            "subjects": subjects, "metrics": metrics}
    (out / "bundle.json").write_text(json.dumps(meta))
    pred.assign(n_avg=count.astype(int)).to_csv(out / "words.tsv", sep="\t", index=False)

    if args.phoneme_results:  # phonemes of each word of the story, with their decoded labels
        pr = Path(args.phoneme_results)
        ph = pd.read_csv(pr / "predictions.tsv", sep="\t", dtype={"task": str})
        ph = ph[ph["task"].astype(str) == str(args.task)].copy()
        ph["order"] = ph["token"].str.split("_").str[3].astype(int)
        ph["key"] = (ph["task"].astype(str) + "_" + ph["sequence_id"].astype(int).astype(str) + "_"
                     + ph["word_index"].astype(int).astype(str))
        wkey = pred["token"].str.rsplit("_", n=1).str[0]
        groups = {k: g.sort_values("order") for k, g in ph.groupby("key")}
        per_word = []
        for k in wkey:
            g = groups.get(k)
            per_word.append([] if g is None else [
                {"ph": r.phoneme, "pred": r.pred, "top3": r.top3.split(";"),
                 "p": [float(v) for v in r.top3_p.split(";")], "voiced": int(r.voiced), "pv": round(float(r.pv), 3),
                 "n": int(r.n_avg)} for r in g.itertuples()])
        pm = json.loads((pr / "metrics.json").read_text())
        (out / "phonemes.json").write_text(json.dumps({"words": per_word, "metrics": pm}))
        print(f"phonemes: {sum(len(w) for w in per_word)} for {len(per_word)} words", file=sys.stderr)
    print(f"saved {len(pred)} words to {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
