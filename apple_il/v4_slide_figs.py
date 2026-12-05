#!/usr/bin/env python3
"""Single-panel versions of the V4 validation figures, sized for the slides (no in-figure title: the slide
has one), plus the position of each point worth marking, so the deck can draw an animated marker on it.

    python v4_slide_figs.py        # after v4_analysis.py figures

Writes results/v4/slides/<name>.png and results/v4/slides/markers.json
({name: {"size_in": [w, h], "marks": {key: [x, y]}}}, x/y = fraction of the image from its top-left).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analysis_plots as ap
from fig_style import FAMILY_COLOUR, INK2, NEUTRAL, plt, quiet_grid
from v4_analysis import AN, MODELS, OUT, STEP, episode_name

SL = OUT / "slides"
SL.mkdir(parents=True, exist_ok=True)
FAM = ["SmolVLA", "ACT", "Diffusion"]
C_V3 = "#8a94a6"
FPS = 30
pe = pd.read_csv(OUT / "per_episode.csv")
tab = pd.read_csv(OUT / "summary.csv")
js = pd.read_csv(OUT / "scores_by_checkpoint.csv")
js["mode"] = js["mode"].astype(str)
markers = {}


def frac(fig, ax, x, y):
    """Data point -> fraction of the saved image, from its top-left (figure saved without a tight bbox)."""
    fig.canvas.draw()
    fx, fy = fig.transFigure.inverted().transform(ax.transData.transform((x, y)))
    return [round(float(fx), 4), round(float(1 - fy), 4)]


def finish(fig, name, marks):
    fig.savefig(SL / f"{name}.png", dpi=220)
    markers[name] = {"size_in": list(fig.get_size_inches()), "marks": marks}
    plt.close(fig)


def mae(model):
    return float(tab[tab.model == model].mae_deg.iloc[0]) if (tab.model == model).any() else np.nan


# ---- s_curve: validation error by checkpoint -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
marks = {}
for fam in FAM:
    g = js[(js.family == fam) & (js.trained_on == "V4") & (js.split == "v4val") & (js["mode"] == "10")].sort_values("step")
    ax.plot(g.step / 1000, g.err, color=FAMILY_COLOUR[fam], lw=2.2, marker="o", ms=6, mec="white")
    ax.text(g.step.iloc[-1] / 1000 + 0.8, g.err.iloc[-1], fam, color=FAMILY_COLOUR[fam], fontsize=9, va="center")
    best = g.loc[g.err.idxmin()]
    marks[fam] = (best.step / 1000, best.err)
v3 = mae("smolvla_v3")
ax.axhline(v3, color=C_V3, lw=1.2, ls=(0, (4, 3)))
ax.text(10, v3 + 0.05, "best V3 model (SmolVLA)", color=INK2, fontsize=8.5, va="bottom")
ax.set_xlabel("training step (k)")
ax.set_ylabel("held-out joint error (deg)")
ax.set_xticks([10, 20, 30])
ax.set_xlim(8, 36)
ax.set_ylim(0, 2.6)
quiet_grid(ax, "y")
marks = {k: frac(fig, ax, *v) for k, v in marks.items()}
marks["v3line"] = frac(fig, ax, 20, v3)
finish(fig, "s_curve", marks)

# ---- s_halved: V3 vs V4 per family on held-out V4 --------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
x = np.arange(3)
w = 0.36
marks = {}
for i, f in enumerate(FAM):
    v3m = mae({"SmolVLA": "smolvla_v3", "ACT": "act_v3", "Diffusion": "diffusion_v3"}[f])
    v4m = mae({"SmolVLA": "smolvla_v4", "ACT": "act_v4", "Diffusion": "diffusion_v4"}[f])
    for dx, v, c in ((-w / 2, v3m, C_V3), (w / 2, v4m, FAMILY_COLOUR[f])):
        if np.isfinite(v):
            ax.bar(i + dx, v, w, color=c)
            ax.text(i + dx, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    marks[f] = (i + w / 2, v4m)
ax.set_xticks(x, FAM)
ax.set_ylabel("held-out joint error (deg)")
ax.set_ylim(0, 4.3)
ax.bar([0], [0], color=C_V3, label="trained on V3 (yesterday)")
ax.bar([0], [0], color="#3a3f47", label="trained on V4 (today)")
ax.legend(loc="upper left", fontsize=8.5)
quiet_grid(ax, "y")
finish(fig, "s_halved", {k: frac(fig, ax, *v) for k, v in marks.items() if np.isfinite(v[1])})

# ---- s_demos: joint error on every held-out demo ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.4, 2.9), layout="constrained")
eps = sorted(pe.episode.unique())
xd = np.arange(len(eps))
for lab, ls, lw, a in (("smolvla_v3", (0, (4, 2)), 1.3, 0.9), ("act_v4", "-", 1.6, 0.9), ("smolvla_v4", "-", 2.4, 1)):
    if not (pe.model == lab).any():
        continue
    g = pe[pe.model == lab].sort_values("episode")
    fam, tr = MODELS[lab][2], MODELS[lab][1]
    ax.plot(xd, g.mae_deg, color=C_V3 if tr != "V4" else FAMILY_COLOUR[fam], ls=ls, lw=lw, alpha=a,
            marker="o" if tr == "V4" else None, ms=4.5, mec="white", label=f"{fam} {tr}")
ax.set_xticks(xd, [episode_name(e) for e in eps], fontsize=8)
ax.set_ylabel("joint error (deg)")
ax.set_ylim(0, None)
quiet_grid(ax, "y")
ax.legend(loc="upper left", ncol=3, fontsize=8.5)
s4 = pe[pe.model == "smolvla_v4"].sort_values("episode")
n_first = [i for i, e in enumerate(eps) if episode_name(e).startswith("N-")]
marks = {"set_n": frac(fig, ax, np.mean(n_first), s4.mae_deg.iloc[n_first].mean() + 0.6),
         "set_l": frac(fig, ax, 1, s4.mae_deg.iloc[:3].mean())}
finish(fig, "s_demos", marks)

# ---- s_path: height + pump on the hardest demo for SmolVLA V4 --------------------------------------------
d4 = dict(np.load(AN / "smolvla_v4.npz", allow_pickle=True))
d3 = dict(np.load(AN / "smolvla_v3.npz", allow_pickle=True))
e = int(pe[pe.model == "smolvla_v4"].sort_values("tip_mm_grasp").episode.iloc[-1])
m4, m3 = d4["episode"] == e, d3["episode"] == e
t = np.arange(m4.sum()) / FPS
fig, axes = plt.subplots(2, 1, figsize=(5.2, 3.5), sharex=True, layout="constrained",
                         gridspec_kw={"height_ratios": [3, 1.2]})
on = np.flatnonzero(d4["actions"][m4, 6] > 0.5)
tg = on[0] / FPS
series = (("human demo", d4["actions"][m4], "#191919", 1.8), ("SmolVLA V3", d3["preds"][m3], C_V3, 1.3),
          ("SmolVLA V4", d4["preds"][m4], FAMILY_COLOUR["SmolVLA"], 1.6))
for k, (lab, P, c, lw) in enumerate(series):
    tip = ap.cup_tip_mm(P[:, :6] * [1, 1, 1, 1, 1, 0])
    axes[0].plot(t, np.hypot(tip[:, 0], tip[:, 1]), color=c, lw=lw, label=lab)
    pon = P[:, 6] > 0.5 if k == 0 else ap.pump_states(P[:, 6])
    axes[1].fill_between(t, 2 - k - 0.3, 2 - k + 0.3, where=pon, color=c, step="mid", lw=0)
axes[0].set_ylabel("reach (mm)")
axes[0].legend(loc="lower right", fontsize=8)
quiet_grid(axes[0], "y")
axes[1].set_yticks([2, 1, 0], ["demo", "V3", "V4"], fontsize=8)
axes[1].set_ylim(-0.6, 2.6)
axes[1].spines["left"].set_visible(False)
axes[1].tick_params(axis="y", length=0)
axes[1].set_xlabel("time (s)")
axes[1].set_ylabel("pump", fontsize=8.5)
tip4 = ap.cup_tip_mm(d4["preds"][m4][:, :6] * [1, 1, 1, 1, 1, 0])
gi = on[0]
marks = {"grasp": frac(fig, axes[0], tg, float(np.hypot(*tip4[gi, :2]))),
         "pump": frac(fig, axes[1], t[-1] * 0.9, 0)}
finish(fig, "s_path", marks)
path_demo = episode_name(e)

# ---- s_pump: extra pump switches, V4 models, current rule vs 2 s minimum on ------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
marks = {}
for i, f in enumerate(FAM):
    lab = {"SmolVLA": "smolvla_v4", "ACT": "act_v4", "Diffusion": "diffusion_v4"}[f]
    r = tab[tab.model == lab]
    if not len(r):
        continue
    a, b = float(r.pump_extra_hold0.iloc[0]), float(r.pump_extra_hold2.iloc[0])
    ax.bar(i - w / 2, a, w, color=FAMILY_COLOUR[f])
    ax.bar(i + w / 2, b, w, color=FAMILY_COLOUR[f], alpha=0.4)
    ax.text(i - w / 2, a + 1.5, f"{a:.0f}", ha="center", va="bottom", fontsize=9)
    ax.text(i + w / 2, b + 1.5, f"{b:.0f}", ha="center", va="bottom", fontsize=9)
    marks[f] = (i + w / 2, b)
ax.bar([0], [0], color="#3a3f47", label="current pump rule")
ax.bar([0], [0], color="#3a3f47", alpha=0.4, label="2 s minimum on-time")
ax.legend(loc="upper right", fontsize=8.5)
ax.set_xticks(np.arange(3), FAM)
ax.set_ylabel("extra pump switches (15 demos)")
ax.set_ylim(0, 105)
quiet_grid(ax, "y")
finish(fig, "s_pump", {k: frac(fig, ax, *v) for k, v in marks.items()})

# ---- s_transfer: each model on both setups --------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.4, 2.9), layout="constrained")
labels = ["V3 model · V3 test", "V3 model · V4 test", "V4 model · V3 test", "V4 model · V4 test"]
ww = 0.26
marks = {}
for i, f in enumerate(FAM):
    def gpu(tr):
        g = js[(js.family == f) & (js.trained_on == tr) & (js.split == "v3d") & (js["mode"] == "10") & (js.step == STEP[(f, tr)])]
        return g.err.min() if len(g) else np.nan
    vals = [gpu("V3"), mae({"SmolVLA": "smolvla_v3", "ACT": "act_v3", "Diffusion": "diffusion_v3"}[f]), gpu("V4"),
            mae({"SmolVLA": "smolvla_v4", "ACT": "act_v4", "Diffusion": "diffusion_v4"}[f])]
    for j, v in enumerate(vals):
        if np.isfinite(v):
            ax.bar(j + (i - 1) * ww, v, ww, color=FAMILY_COLOUR[f], label=f if j == 0 else None)
            ax.text(j + (i - 1) * ww, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(np.arange(4), labels, fontsize=9)
ax.set_ylabel("joint error (deg)")
ax.set_ylim(0, 9.2)
quiet_grid(ax, "y")
ax.legend(loc="upper left", ncol=3, fontsize=8.5)
marks = {"v4_on_v3": frac(fig, ax, 2, 7.4), "v4_on_v4": frac(fig, ax, 3, 1.6), "v3_on_v4": frac(fig, ax, 1 - ww, 2.3)}
finish(fig, "s_transfer", marks)

# ---- s_speed: accuracy vs re-plan time on the station Mac ------------------------------------------------
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
marks = {}
for lab in ("smolvla_v4", "act_v4", "diffusion_v4"):
    fam = MODELS[lab][2]
    if not (pe.model == lab).any():
        continue
    ms = float(pe[pe.model == lab].mac_replan_ms.median())
    err = mae(lab)
    ax.scatter([ms], [err], s=90, color=FAMILY_COLOUR[fam], edgecolor="white", zorder=3)
    left = fam == "SmolVLA"  # keep its label clear of the 333 ms line
    ax.text(ms / 1.35 if left else ms * 1.12, err, f"{fam}\n{ms:.0f} ms", fontsize=8.5, va="center",
            ha="right" if left else "left")
    marks[fam] = (ms, err)
ax.axvline(333, color="#c0392b", lw=1, ls=(0, (4, 3)))
ax.text(333 * 0.93, 0.15, "re-plan every 333 ms", color="#c0392b", fontsize=8.5, ha="right")
ax.set_xscale("log")
ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(10, 1500)
ax.set_ylim(0, 2.5)
ax.set_xlabel("re-plan time on the station Mac (ms, log)")
ax.set_ylabel("held-out joint error (deg)")
quiet_grid(ax, "y")
finish(fig, "s_speed", {k: frac(fig, ax, *v) for k, v in marks.items()})

(SL / "markers.json").write_text(json.dumps({**markers, "_path_demo": path_demo}, indent=1))
print("wrote", SL, sorted(markers))
