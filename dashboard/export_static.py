#!/usr/bin/env python3
"""Export a self-contained HTML version of the dashboard (no server needed) for the first N words.

    python dashboard/export_static.py --bundle results/words/dashboard --n-words 240 --out dashboard_static.html

Signals are quantized to int8 per word to keep the file small (a few MB). The page loads Plotly from cdn.plot.ly.
"""
import argparse, base64, json
from pathlib import Path
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--bundle", default="results/words/dashboard")
p.add_argument("--n-words", type=int, default=240)
p.add_argument("--out", default="dashboard_static.html")
a = p.parse_args()
B = Path(a.bundle)
z = np.load(B / "bundle.npz")
ev, sg, xy = z["evoked"].astype(np.float32), z["single"].astype(np.float32), z["sensor_xy"]
meta = json.loads((B / "bundle.json").read_text())
W = pd.read_csv(B / "words.tsv", sep="\t").iloc[: a.n_words]
T = np.array(meta["times"])
win = (T > 0.05) & (T < 0.5)
top = np.argsort(-np.sqrt((ev.mean(0)[:, win] ** 2).mean(1)))[:14]
tt = np.round(np.arange(-0.2, 0.801, 0.05), 2)
ti = [int(np.argmin(np.abs(T - t))) for t in tt]

def q(x):
    s = float(np.abs(x).max()) or 1.0
    return base64.b64encode(np.clip(np.round(x / s * 127), -127, 127).astype(np.int8).tobytes()).decode(), s

words = []
for i in range(len(W)):
    r = W.iloc[i]
    topo = np.stack([ev[i][:, max(j - 2, 0): j + 3].mean(1) for j in ti], 1)  # 208 x 21
    e, es = q(ev[i][top]); s1, ss = q(sg[i][top]); tp, ts = q(topo); g, gs = q(ev[i].std(0))
    words.append({"word": str(r["word"]), "w": r["w"], "rank": int(r["rank"]), "n": int(r["n_avg"]),
                  "top": r["top10"].split(";"), "sim": [float(v) for v in r["top10_sim"].split(";")],
                  "ev": e, "evs": es, "sg": s1, "sgs": ss, "tp": tp, "tps": ts, "gfp": g, "gfps": gs})
m = meta["metrics"]
data = {"times": T.round(3).tolist(), "topo_times": tt.tolist(), "ch": [meta["ch_names"][c] for c in top],
        "xy": np.round(xy, 4).tolist(), "story": meta["story"], "n_subjects": len(meta["subjects"]),
        "metrics": {k: m[k] for k in ("group_top10_balanced", "group_top10_balanced_p", "single_trial_top10_balanced",
                                      "chance_top10", "vocab_size", "averaging_curve", "time_curve")},
        "words": words}
if (B / "phonemes.json").exists():
    ph = json.loads((B / "phonemes.json").read_text())
    pm = ph["metrics"]
    for w, plist in zip(words, ph["words"][: len(words)]):
        w["ph"] = [[x["ph"], x["pred"], x["top3"], x["pv"], x["voiced"]] for x in plist]
    data["ph_metrics"] = {k: pm[k] for k in ("phonemes", "chance_id", "group_id_bacc", "mean_id_bacc", "group_voicing_auc",
                                            "group_voicing_bacc", "mean_manner_bacc", "manners", "subjects_sig_id",
                                            "subjects_sig_voicing", "subjects", "time_curve", "group_confusion")}
tpl = (Path(__file__).parent / "static_template.html").read_text()
Path(a.out).write_text(tpl.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB, {len(words)} words)")
