#!/usr/bin/env python3
"""Interactive dashboard: play back a story word by word, showing the decoded word and the MEG behind it.

    python dashboard/app.py --bundle results/words/dashboard      # then open http://127.0.0.1:8050

The bundle comes from ``dashboard/build_bundle.py``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html
from scipy.interpolate import griddata

BG, PANEL, GRID, TEXT, MUTED = "#0b0d12", "#12151d", "#222734", "#e6e8ee", "#8a90a0"
ACCENT, GOOD, WARN, BAD = "#4cc9f0", "#3ddc97", "#f7b801", "#6b7080"

p = argparse.ArgumentParser()
p.add_argument("--bundle", default="results/words/dashboard")
p.add_argument("--port", type=int, default=8050)
p.add_argument("--host", default="127.0.0.1")
args, _ = p.parse_known_args()

B = Path(args.bundle)
npz = np.load(B / "bundle.npz")
EVOKED, SINGLE, XY = npz["evoked"].astype(np.float32), npz["single"].astype(np.float32), npz["sensor_xy"]
META = json.loads((B / "bundle.json").read_text())
WORDS = pd.read_csv(B / "words.tsv", sep="\t")
T = np.array(META["times"])
M = META["metrics"]
CH = META["ch_names"]
PH = json.loads((B / "phonemes.json").read_text()) if (B / "phonemes.json").exists() else None

# sensors with the largest average response 50-500 ms after onset: the ones shown as traces
win = (T > 0.05) & (T < 0.5)
TOP = np.argsort(-np.sqrt((EVOKED.mean(0)[:, win] ** 2).mean(1)))[:14]


def layout(fig, h, title=None, **kw):
    fig.update_layout(height=h, margin=dict(l=48, r=16, t=36 if title else 12, b=36), paper_bgcolor=PANEL,
                      plot_bgcolor=PANEL, font=dict(color=TEXT, size=12), showlegend=False,
                      title=dict(text=title, font=dict(size=13, color=MUTED), x=0.01) if title else None, **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def traces_fig(i, t_cursor):
    fig = go.Figure()
    ev, sg = EVOKED[i][TOP], SINGLE[i][TOP]
    scale = np.percentile(np.abs(EVOKED[:, TOP]), 99) * 1.2
    for k, ch in enumerate(TOP):
        off = -k * 2 * scale
        fig.add_scatter(x=T, y=sg[k] * 0.35 + off, line=dict(color="#39404f", width=1), hoverinfo="skip")
        fig.add_scatter(x=T, y=ev[k] + off, line=dict(color=ACCENT, width=1.6), name=CH[ch],
                        hovertemplate=f"{CH[ch]}<br>%{{x:.2f}} s<extra></extra>")
    fig.add_vline(x=0, line=dict(color=GOOD, width=1, dash="dot"))
    fig.add_vline(x=t_cursor, line=dict(color=WARN, width=1))
    fig.add_vrect(x0=0, x1=0.8, fillcolor=ACCENT, opacity=0.05, line_width=0)
    fig.update_yaxes(tickvals=[-k * 2 * scale for k in range(len(TOP))], ticktext=[CH[c] for c in TOP],
                     tickfont=dict(size=9, color=MUTED), showgrid=False, zeroline=False)
    fig.update_xaxes(title="time from word onset (s)", range=[T[0], T[-1]])
    return layout(fig, 430, "MEG around the word (blue: average over all listeners, grey: one listener)")


def butterfly_fig(i, t_cursor):
    fig = go.Figure()
    ev = EVOKED[i]
    for k in range(0, ev.shape[0], 3):
        fig.add_scatter(x=T, y=ev[k], line=dict(color="rgba(76,201,240,0.18)", width=1), hoverinfo="skip")
    gfp = ev.std(0)
    fig.add_scatter(x=T, y=gfp * 3, line=dict(color=WARN, width=2), name="GFP x3")
    fig.add_vline(x=0, line=dict(color=GOOD, width=1, dash="dot"))
    fig.add_vline(x=t_cursor, line=dict(color=WARN, width=1))
    fig.update_xaxes(title="s")
    fig.update_yaxes(title="fT")
    return layout(fig, 220, "All 208 sensors + global field power")


GX, GY = np.meshgrid(np.linspace(XY[:, 0].min(), XY[:, 0].max(), 70), np.linspace(XY[:, 1].min(), XY[:, 1].max(), 70))


def topo_fig(i, t_cursor):
    j = int(np.argmin(np.abs(T - t_cursor)))
    v = EVOKED[i][:, max(j - 2, 0): j + 3].mean(1)
    Z = griddata(XY, v, (GX, GY), method="cubic")
    lim = np.nanpercentile(np.abs(EVOKED[i]), 98)
    fig = go.Figure(go.Heatmap(x=GX[0], y=GY[:, 0], z=Z, colorscale="RdBu_r", zmin=-lim, zmax=lim,
                               colorbar=dict(thickness=8, len=0.8, title=dict(text="fT", side="right"))))
    fig.add_scatter(x=XY[:, 0], y=XY[:, 1], mode="markers", marker=dict(size=3, color="#0b0d12"),
                    text=CH, hovertemplate="%{text}<extra></extra>")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    return layout(fig, 260, f"Sensor map at {T[j]:+.2f} s")


def topk_fig(i):
    row = WORDS.iloc[i]
    guesses = row["top10"].split(";")
    sims = [float(s) for s in row["top10_sim"].split(";")]
    colors = [GOOD if g == row["w"] else ACCENT for g in guesses]
    fig = go.Figure(go.Bar(x=sims[::-1], y=[f"{k + 1}. {g}" for k, g in enumerate(guesses)][::-1], orientation="h",
                           marker_color=colors[::-1], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="cosine similarity to decoded vector")
    return layout(fig, 300, "Top-10 decoded words")


def curves_fig():
    tc = M["time_curve"]
    fig = go.Figure(go.Scatter(x=tc["times"], y=tc["r"], line=dict(color=ACCENT, width=2), mode="lines+markers",
                               marker=dict(size=4)))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_vline(x=0, line=dict(color=GOOD, width=1, dash="dot"))
    fig.update_xaxes(title="time from word onset (s)")
    fig.update_yaxes(title="decoding r")
    return layout(fig, 240, "When is word meaning decodable?")


def avg_fig():
    c = pd.DataFrame(M["averaging_curve"])
    fig = go.Figure(go.Scatter(x=c["n_recordings"], y=c["top10_balanced"] * 100, mode="lines+markers",
                               line=dict(color=GOOD, width=2)))
    fig.add_hline(y=M["chance_top10"] * 100, line=dict(color=BAD, dash="dot"),
                  annotation_text="chance", annotation_font_color=MUTED)
    fig.update_xaxes(title="recordings averaged per word", type="log")
    fig.update_yaxes(title="top-10 acc. (%)")
    return layout(fig, 240, "Averaging listeners boosts decoding")


def timing_fig():
    """Word and phoneme decoding over time, each scaled to its own peak above chance."""
    fig = go.Figure()
    tc = M["time_curve"]
    r = np.array(tc["r"])
    fig.add_scatter(x=tc["times"], y=r / r.max(), name="word meaning", line=dict(color=ACCENT, width=2))
    if PH:
        pt = PH["metrics"]["time_curve"]
        v = np.array(pt["voicing_auc"]) - 0.5
        i = np.array(pt["id_bacc"]) - PH["metrics"]["chance_id"]
        fig.add_scatter(x=pt["times"], y=v / v.max(), name="phoneme voicing", line=dict(color=WARN, width=2))
        fig.add_scatter(x=pt["times"], y=i / i.max(), name="phoneme identity", line=dict(color=GOOD, width=2))
    fig.add_vline(x=0, line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1, dash="dot"))
    fig.update_xaxes(title="time from onset (s)")
    fig.update_yaxes(title="above chance (scaled to peak)")
    layout(fig, 260, "Phoneme information is brief; word meaning lasts longer")
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)))
    return fig


def confusion_fig():
    pm = PH["metrics"]
    cm = np.array(pm["group_confusion"]) * 100
    fig = go.Figure(go.Heatmap(z=cm, x=pm["phonemes"], y=pm["phonemes"], colorscale="Viridis", zmin=0,
                               zmax=np.percentile(cm, 99.5), colorbar=dict(thickness=8, title=dict(text="%", side="right")),
                               hovertemplate="heard %{y}, decoded %{x}: %{z:.1f}%<extra></extra>"))
    fig.update_xaxes(title="decoded", tickfont=dict(size=9))
    fig.update_yaxes(title="heard", tickfont=dict(size=9), autorange="reversed")
    return layout(fig, 380, "Phoneme confusion matrix (averaged recordings)")


def phoneme_strip(i):
    if not PH:
        return []
    chips = []
    for ph in PH["words"][i]:
        c = GOOD if ph["pred"] == ph["ph"] else WARN if ph["ph"] in ph["top3"] else BAD
        vc = GOOD if (ph["pv"] > 0.5) == bool(ph["voiced"]) else BAD
        chips.append(html.Div(className="ph", children=[
            html.Span(f"/{ph['ph']}/", className="ph-true"),
            html.Span(ph["pred"], className="ph-pred", style={"color": c}),
            html.Div(className="ph-v", title=f"P(voiced) = {ph['pv']:.2f}", children=[
                html.Div(style={"width": f"{ph['pv'] * 100:.0f}%", "background": vc})])]))
    return chips


def tile(label, value, sub=None, color=TEXT):
    return html.Div(className="tile", children=[
        html.Div(label, className="tile-label"), html.Div(value, className="tile-value", style={"color": color}),
        html.Div(sub or "", className="tile-sub")])


def transcript(i):
    lo = max(0, i - 24)
    spans = []
    for k in range(lo, i + 1):
        r = WORDS.iloc[k]
        rank = int(r["rank"])
        c = GOOD if rank == 0 else WARN if 0 <= rank < 10 else BAD
        spans.append(html.Span(className="tok" + (" cur" if k == i else ""), children=[
            html.Span(str(r["word"]), className="tok-true"),
            html.Span(r["top10"].split(";")[0], className="tok-pred", style={"color": c})]))
    return spans


app = Dash(__name__, title="MEG word decoder")
n = len(WORDS)
# open on the first word decoded exactly, so the demo starts on a hit
hits = np.where(WORDS["rank"].to_numpy() == 0)[0]
START = int(hits[0]) if len(hits) else 0
app.layout = html.Div(className="page", children=[
    html.Div(className="header", children=[
        html.Div([html.Span("●", className="live-dot"), html.Span(" MEG Speech Decoder", className="brand")]),
        html.Div(f"MEG-MASC · story “{META['story']}” · {len(META['subjects'])} listeners · 208-ch KIT MEG",
                 className="header-sub"),
    ]),
    html.Div(className="tiles", children=[
        tile("Top-10 accuracy, averaged listeners", f"{M['group_top10_balanced'] * 100:.1f}%",
             f"chance {M['chance_top10'] * 100:.0f}% · p = {M['group_top10_balanced_p']:.3f}", GOOD),
        tile("Top-10 accuracy, single trial", f"{M['single_trial_top10_balanced'] * 100:.1f}%",
             "one listener, one hearing"),
        tile("Vocabulary", f"{M['vocab_size']} words", "most frequent words, balanced over types"),
        tile("Model", "Ridge → GloVe", "0–0.8 s, 50 ms bins, leave-one-story-out"),
    ] + ([
        tile("Phoneme identity, averaged listeners", f"{PH['metrics']['group_id_bacc'] * 100:.1f}%",
             f"39 classes · chance {PH['metrics']['chance_id'] * 100:.1f}% · single trial "
             f"{PH['metrics']['mean_id_bacc'] * 100:.1f}%", GOOD),
        tile("Voicing, averaged listeners", f"AUC {PH['metrics']['group_voicing_auc']:.2f}",
             f"balanced acc. {PH['metrics']['group_voicing_bacc'] * 100:.0f}% · chance 50%", GOOD),
        tile("Manner of articulation", f"{PH['metrics']['mean_manner_bacc'] * 100:.1f}%",
             f"single trial · chance {100 / len(PH['metrics']['manners']):.1f}%"),
        tile("Significant subjects", f"{PH['metrics']['subjects_sig_id']}/{len(PH['metrics']['subjects'])} identity",
             f"{PH['metrics']['subjects_sig_voicing']}/{len(PH['metrics']['subjects'])} voicing · permutation p < 0.05"),
    ] if PH else [])),
    html.Div(className="controls", children=[
        html.Button("⏮", id="prev", className="btn"), html.Button("▶ Play", id="play", className="btn primary"),
        html.Button("⏭", id="next", className="btn"),
        html.Div(dcc.Slider(id="idx", min=0, max=n - 1, step=1, value=START, marks=None, allow_direct_input=False,
                            tooltip={"placement": "bottom"}), className="slider"),
        html.Div(dcc.Slider(id="tcur", min=-0.2, max=0.8, step=0.05, value=0.3, marks=None, allow_direct_input=False,
                            tooltip={"placement": "bottom"}), className="slider small", title="time cursor (s)"),
        dcc.Checklist(id="vocab-only", options=[{"label": " in-vocabulary words only", "value": "v"}], value=["v"],
                      className="check"),
        dcc.Interval(id="tick", interval=1400, disabled=True),
    ]),
    html.Div(className="grid", children=[
        html.Div(className="panel wide", children=[dcc.Graph(id="traces", config={"displayModeBar": False})]),
        html.Div(className="panel", children=[
            html.Div("Heard word", className="kicker"), html.Div(id="true-word", className="big-word"),
            html.Div("Decoded from brain activity", className="kicker"), html.Div(id="pred-word", className="big-word pred"),
            html.Div(id="rank-badge", className="badge"),
            html.Div("Phonemes: heard (top), decoded (middle), P(voiced) bar", className="kicker") if PH else None,
            html.Div(id="phon", className="phon"),
            dcc.Graph(id="topk", config={"displayModeBar": False})]),
        html.Div(className="panel", children=[dcc.Graph(id="topo", config={"displayModeBar": False})]),
        html.Div(className="panel", children=[dcc.Graph(id="butterfly", config={"displayModeBar": False})]),
        html.Div(className="panel", children=[dcc.Graph(figure=curves_fig(), config={"displayModeBar": False})]),
        html.Div(className="panel", children=[dcc.Graph(figure=avg_fig(), config={"displayModeBar": False})]),
        *([html.Div(className="panel", children=[dcc.Graph(figure=timing_fig(), config={"displayModeBar": False})]),
           html.Div(className="panel", children=[dcc.Graph(figure=confusion_fig(), config={"displayModeBar": False})])]
          if PH else []),
        html.Div(className="panel full", children=[
            html.Div("Transcript: heard word (top) and decoded top-1 (bottom; green = exact, amber = in top 10)",
                     className="kicker"), html.Div(id="transcript", className="transcript")]),
    ]),
])


@app.callback(Output("tick", "disabled"), Output("play", "children"), Input("play", "n_clicks"),
              State("tick", "disabled"), prevent_initial_call=True)
def toggle(_, disabled):
    return (not disabled), ("⏸ Pause" if disabled else "▶ Play")


@app.callback(Output("idx", "value"), Input("tick", "n_intervals"), Input("prev", "n_clicks"),
              Input("next", "n_clicks"), State("idx", "value"), State("vocab-only", "value"),
              prevent_initial_call=True)
def step(_, __, ___, i, vonly):
    d = -1 if ctx.triggered_id == "prev" else 1
    j = i
    for _ in range(n):
        j = (j + d) % n
        if not vonly or WORDS["in_vocab"].iloc[j]:
            return j
    return i


@app.callback(Output("traces", "figure"), Output("butterfly", "figure"), Output("topo", "figure"),
              Output("topk", "figure"), Output("true-word", "children"), Output("pred-word", "children"),
              Output("pred-word", "style"), Output("rank-badge", "children"), Output("transcript", "children"), Output("phon", "children"),
              Input("idx", "value"), Input("tcur", "value"))
def update(i, tc):
    r = WORDS.iloc[i]
    rank = int(r["rank"])
    pred = r["top10"].split(";")[0]
    col = GOOD if rank == 0 else WARN if 0 <= rank < 10 else TEXT
    badge = ("exact match" if rank == 0 else f"true word ranked #{rank + 1} of {M['vocab_size']}" if rank >= 0
             else "word outside the 250-word vocabulary")
    badge += f" · averaged over {int(r['n_avg'])} recordings"
    return (traces_fig(i, tc), butterfly_fig(i, tc), topo_fig(i, tc), topk_fig(i), str(r["word"]), pred,
            {"color": col}, badge, transcript(i), phoneme_strip(i))


if __name__ == "__main__":
    app.run(host=args.host, port=args.port, debug=False)
