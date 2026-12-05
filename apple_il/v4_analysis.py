#!/usr/bin/env python3
"""Validation of the V4 models on the held-out V4 test set (L, L1, M, M1, N; never trained on),
compared with the V3 models on the same episodes.

    ../IMECHackathon2026/.venv/bin/python v4_analysis.py replay [label ...]   # frame-by-frame replays (Mac, MPS)
    ../IMECHackathon2026/.venv/bin/python v4_analysis.py figures              # tables + figures from the replays

replay  -> results/v4/analysis/<label>.npz: every held-out frame through the policy, re-planning every
           10 frames as on the arm (eval_replay.replay), with the recorded action and state.
figures -> results/v4/: per_episode.csv, summary.csv, scores_by_checkpoint.csv, figures V1-V6, FIGURES.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
OUT = here / "results/v4"
AN = OUT / "analysis"
DEPLOY = here.parent / "deploy"
VAL = "merged/apple_v4_val_fix8"
RECIPE = json.loads((here / "v4_recipe.json").read_text())
VAL_NAMES = [r.split("_hand")[0].removeprefix("apple_v4_").upper() for r in RECIPE["splits"]["v4_val"]]
EPS_PER_REC = 3
FPS = 30

# label: (deploy folder, trained on, family, job repo or None)
MODELS = {
    "smolvla_v4": ("smolvla_v4aug_20k", "V4", "SmolVLA"),
    "act_v4": ("act_v4_c50aug_20k", "V4", "ACT"),
    "diffusion_v4": ("diffusion_v4_ddim10_20k", "V4", "Diffusion"),
    "smolvla_v3": ("smolvla_aug_s3_20k", "V3", "SmolVLA"),
    "smolvla_v3v10img": ("smolvla_v10img_20k", "V3+V1/V2", "SmolVLA"),
    "act_v3": ("act_c50aug_15k", "V3", "ACT"),
    "diffusion_v3": ("diffusion_ddim10_20k", "V3", "Diffusion"),
}
JOBS = {"SmolVLA": "smolvla_v4_aug", "ACT": "act_v4_c50_aug", "Diffusion": "diffusion_v4"}
# Checkpoints actually replayed (the deploy copies), so every bar of one family is the same model.
STEP = {("SmolVLA", "V3"): 20000, ("ACT", "V3"): 15000, ("Diffusion", "V3"): 20000,
        ("SmolVLA", "V4"): 20000, ("ACT", "V4"): 20000, ("Diffusion", "V4"): 20000}
V3_RUNS = {"SmolVLA": "smolvla_fix8_aug_s3", "ACT": "act_fix8_c50_aug", "Diffusion": "diffusion_fix8"}


def episode_name(e):
    rec, k = divmod(int(e), EPS_PER_REC)
    return f"{VAL_NAMES[rec]}-{k + 1}"


def replay(labels):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    sys.path.insert(0, str(here))
    import eval_replay as ev

    AN.mkdir(parents=True, exist_ok=True)
    data = LeRobotDataset(VAL)
    for label in labels or MODELS:
        dst = AN / f"{label}.npz"
        if dst.exists():
            print(label, "already replayed")
            continue
        folder = DEPLOY / MODELS[label][0]
        policy, pre, post = ev.load(str(folder), "10")
        preds, actions, states, ep, sec = ev.replay(policy, pre, post, data, range(data.meta.total_episodes), None)
        np.savez(dst, preds=preds, actions=actions, states=states, episode=ep, infer_s=sec,
                 source=(folder / "SOURCE.txt").read_text().strip())
        print(label, "saved", len(preds), "frames", flush=True)


if __name__ == "__main__" and sys.argv[1] == "replay":
    replay(sys.argv[2:])
    sys.exit()

import analysis_plots as ap  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from fig_style import FAMILY_COLOUR, INK2, NEUTRAL, category_axis, header, plt, quiet_grid, save  # noqa: E402

FAMILIES = ["SmolVLA", "ACT", "Diffusion"]
C_V3 = "#8a94a6"


def pump(level, on_th, off_th, hold):
    out, on, since = [], False, 0
    for i, v in enumerate(level):
        if not on and v >= on_th:
            on, since = True, i
        elif on and v <= off_th and i - since >= hold:
            on = False
        out.append(on)
    return np.array(out)


def switches(on):
    d = np.diff(on.astype(int))
    return [(i + 1, 1) for i in np.flatnonzero(d == 1)] + [(i + 1, -1) for i in np.flatnonzero(d == -1)]


def extra_switches(pred_level, true_on, hold_frames):
    true, left = switches(true_on), list(switches(pump(pred_level, 0.6, 0.4, hold_frames)))
    for t, sign in true:
        near = [g for g in left if g[1] == sign and abs(g[0] - t) <= 3 * FPS]
        if near:
            left.remove(min(near, key=lambda g: abs(g[0] - t)))
    return len(left)


def replan_ms(infer_s):
    """Median time of the frames that actually ran the model (re-planning every 10 frames: the slowest 10%)."""
    x = np.sort(np.asarray(infer_s, dtype=float))
    return float(np.median(x[-max(1, len(x) // 10):]) * 1000)


V3_STYLE = {"V3": (0, (4, 2)), "V3+V1/V2": (0, (1, 1.5))}


def load(label):
    d = np.load(AN / f"{label}.npz", allow_pickle=True)
    return {k: d[k] for k in d.files}


def job_scores():
    rows = []
    for fam, run in JOBS.items():
        for line in open(hf_hub_download(f"hack202612/{run}_apple_v4", "eval/results.jsonl")):
            r = json.loads(line)
            split = "train" if r["label"].endswith("-train") else "v3d" if r["label"].endswith("-v3d") else "v4val"
            rows.append({"family": fam, "trained_on": "V4", "split": split, "step": int(r["model"].split("/")[4]),
                         "mode": r["mode"], "err": r["err"], "err_moving": r["err_moving"],
                         "pump_extra": r["pump_extra"], "pump_missed": r["pump_missed"],
                         "infer_ms_p50": r["infer_ms_p50"], "infer_ms_p99": r["infer_ms_p99"]})
    for line in open(here / "results/all_scores.jsonl"):  # V3 models on V3 held-out D and V3 train
        r = json.loads(line)
        for fam, run in V3_RUNS.items():
            if r.get("run") == run or r.get("label") in (run, run + "-train", run + "_r"):
                split = "train" if r["label"].endswith("-train") else "v3d"
                rows.append({"family": fam, "trained_on": "V3", "split": split,
                             "step": int(r["model"].split("checkpoints/")[1][:6]), "mode": str(r["mode"]),
                             "err": r["err"], "err_moving": r["err_moving"], "pump_extra": r["pump_extra"],
                             "pump_missed": r["pump_missed"], "infer_ms_p50": r["infer_ms_p50"],
                             "infer_ms_p99": r["infer_ms_p99"]})
    return pd.DataFrame(rows).drop_duplicates()


def main():
    runs = {k: load(k) for k in MODELS if (AN / f"{k}.npz").exists()}
    missing = [k for k in MODELS if k not in runs]
    if missing:
        print("not replayed yet (left out):", missing)

    # ---- per-episode validation metrics ------------------------------------------------------------------
    rows = []
    for label, d in runs.items():
        _, trained, fam = MODELS[label]
        for e in np.unique(d["episode"]):
            m = d["episode"] == e
            r, _, _ = ap.episode_metrics(d["preds"][m], d["actions"][m], d["states"][m])
            for hold_s in (0, 2):
                r[f"pump_extra_hold{hold_s}"] = extra_switches(d["preds"][m, 6], d["actions"][m, 6] > 0.5, hold_s * FPS)
            rows.append({"model": label, "family": fam, "trained_on": trained, "episode": int(e),
                         "demo": episode_name(e), "mac_replan_ms": replan_ms(d["infer_s"]), **r})
    pe = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    pe.to_csv(OUT / "per_episode.csv", index=False)
    cols = ["mae_deg", "tip_mm", "tip_mm_grasp", "deg_grasp", "tip_mm_release", "pump_extra_hold0",
            "pump_extra_hold2", "jerk", "replan_jump_deg"]
    agg = {c: ("sum" if c.startswith("pump_extra") else "mean") for c in cols}
    tab = pe.groupby(["model", "family", "trained_on"]).agg(agg).reset_index()
    tab.round(3).to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(tab.round(2).to_string(index=False))

    js = job_scores()
    js.to_csv(OUT / "scores_by_checkpoint.csv", index=False)

    # ---- V1: validation curve per checkpoint -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for fam in FAMILIES:
        g = js[(js.family == fam) & (js.trained_on == "V4") & (js.split == "v4val") & (js["mode"] == "10")].sort_values("step")
        ax.plot(g.step / 1000, g.err, color=FAMILY_COLOUR[fam], lw=2.2, marker="o", ms=6, mec="white", label=f"{fam} V4")
        v3 = tab[(tab.family == fam) & (tab.trained_on == "V3")]
        if len(v3):
            ax.axhline(v3.mae_deg.item(), color=FAMILY_COLOUR[fam], lw=1.1, ls=(0, (4, 3)), alpha=0.8)
            ax.text(33.8, v3.mae_deg.item() + 0.04, f"{fam} V3", color=FAMILY_COLOUR[fam], fontsize=8.5,
                    va="bottom", ha="right")
    ax.set_xlabel("training step (k)")
    ax.set_ylabel("joint error on held-out V4 (deg)")
    ax.set_xticks([10, 20, 30])
    ax.set_xlim(8, 34)
    ax.set_ylim(0, None)
    quiet_grid(ax, "y")
    ax.legend(loc="lower left")
    header(fig, "V1  Validation error by checkpoint")
    save(fig, OUT / "V1_validation_curve.png")

    # ---- V2: per joint + pump on held-out V4, V4 vs V3 per family ----------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw={"wspace": 0.32})
    w = 0.38
    ax = axes[0]
    x = np.arange(len(FAMILIES))
    for k, (trained, colour_of) in enumerate((("V3", lambda f: C_V3), ("V4", lambda f: FAMILY_COLOUR[f]))):
        vals = [tab[(tab.family == f) & (tab.trained_on == trained)].mae_deg.max() for f in FAMILIES]
        bars = ax.bar(x + (k - 0.5) * w, vals, w, color=[colour_of(f) for f in FAMILIES], label=f"trained on {trained}")
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, FAMILIES)
    ax.set_ylabel("joint error (deg)")
    ax.set_ylim(0, np.nanmax(tab.mae_deg) * 1.45)
    quiet_grid(ax, "y")
    ax.legend(loc="upper right")
    ax.set_title("(a) Joint error, held-out V4")

    ax = axes[1]
    joints = ["J1", "J2", "J3", "J4", "J5"]
    xj = np.arange(5)
    ww = 0.8 / len(FAMILIES)
    for i, f in enumerate(FAMILIES):
        lab = next((k for k in runs if MODELS[k][2] == f and MODELS[k][1] == "V4"), None)
        if lab is None:
            continue
        d = runs[lab]
        pj = np.abs(d["preds"][:, :5] - d["actions"][:, :5]).mean(0)
        ax.bar(xj + (i - 1) * ww, pj, ww, color=FAMILY_COLOUR[f], label=f"{f} V4")
    ax.set_xticks(xj, joints)
    ax.set_ylabel("joint error (deg)")
    quiet_grid(ax, "y")
    ax.legend(loc="upper right")
    ax.set_title("(b) Per joint, V4 models")

    ax = axes[2]
    for k, (col, rule) in enumerate((("pump_extra_hold0", "current rule"), ("pump_extra_hold2", "2 s min on"))):
        vals = [tab[(tab.family == f) & (tab.trained_on == "V4")][col].max() for f in FAMILIES]
        bars = ax.bar(x + (k - 0.5) * w, vals, w, color=[FAMILY_COLOUR[f] for f in FAMILIES],
                      alpha=1.0 if k == 0 else 0.45, label=rule)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, FAMILIES)
    ax.set_ylabel(f"extra pump switches ({pe.episode.nunique()} demos)")
    ax.set_ylim(0, max(1, np.nanmax(tab[tab.trained_on == "V4"].pump_extra_hold0)) * 1.45)
    quiet_grid(ax, "y")
    ax.legend(loc="upper right")
    ax.set_title("(c) Pump flicker, V4 models")
    header(fig, "V2  Held-out V4 accuracy and pump")
    save(fig, OUT / "V2_heldout_accuracy.png")

    # ---- V3: per held-out demo, every model ---------------------------------------------------------------
    order = [k for k in MODELS if k in runs]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"hspace": 0.3})
    demos = [episode_name(e) for e in sorted(pe.episode.unique())]
    xd = np.arange(len(demos))
    for ax, col, ylab in ((axes[0], "mae_deg", "joint error (deg)"), (axes[1], "tip_mm_grasp", "cup-tip error at grasp (mm)")):
        for lab in order:
            g = pe[pe.model == lab].sort_values("episode")
            fam, trained = MODELS[lab][2], MODELS[lab][1]
            v4 = trained == "V4"
            ax.plot(xd, g[col], color=FAMILY_COLOUR[fam], lw=2 if v4 else 1.2, alpha=1 if v4 else 0.55,
                    ls="-" if v4 else V3_STYLE[trained], marker="o" if v4 else None, ms=4.5, mec="white",
                    label=f"{fam} {trained}" if ax is axes[0] else None)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, None)
        quiet_grid(ax, "y")
    axes[1].set_xticks(xd, demos, rotation=0, fontsize=8)
    axes[1].set_xlabel("held-out demonstration")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    header(fig, "V3  Every held-out demonstration")
    save(fig, OUT / "V3_per_demo.png")

    # ---- V4: cup-tip path on the hardest held-out demo for the best V4 model ------------------------------
    best = tab[tab.trained_on == "V4"].sort_values("mae_deg").model.iloc[0]
    e = int(pe[pe.model == best].sort_values("tip_mm_grasp").episode.iloc[-1])
    ref = runs[best]
    m = ref["episode"] == e
    t = np.arange(m.sum()) / FPS
    reach = lambda p: np.hypot(p[:, 0], p[:, 1])  # noqa: E731
    series = [("demonstration", ref["actions"][m], "#191919", 1.8)]
    for lab in order:
        if MODELS[lab][2] == MODELS[best][2]:
            d = runs[lab]
            v4 = MODELS[lab][1] == "V4"
            series.append((f"{MODELS[lab][2]} {MODELS[lab][1]}", d["preds"][d["episode"] == e],
                           FAMILY_COLOUR[MODELS[lab][2]] if v4 else (C_V3 if MODELS[lab][1] == "V3" else "#c3c9d3"), 1.5))
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={"height_ratios": [3, 3, 1.6], "hspace": 0.25})
    on = np.flatnonzero(ref["actions"][m, 6] > 0.5)
    for a in axes:
        a.axvspan((on[0] - 15) / FPS, (on[0] + 15) / FPS, color="#fff3c4", zorder=0, gid="bg",
                  label="grasp ±0.5 s" if a is axes[0] else None)
    for k, (lab, P, c, lw) in enumerate(series):
        tip = ap.cup_tip_mm(P[:, :6] * [1, 1, 1, 1, 1, 0])
        axes[0].plot(t, reach(tip), color=c, lw=lw, label=lab)
        axes[1].plot(t, tip[:, 2], color=c, lw=lw)
        pon = P[:, 6] > 0.5 if k == 0 else ap.pump_states(P[:, 6])
        y = len(series) - 1 - k
        axes[2].fill_between(t, y - 0.32, y + 0.32, where=pon, color=c, step="mid", lw=0)
    axes[0].set_ylabel("reach (mm)")
    axes[1].set_ylabel("height (mm)")
    for a in axes[:2]:
        quiet_grid(a, "y")
    axes[2].set_yticks(list(range(len(series)))[::-1], [s[0] for s in series], fontsize=8.5)
    axes[2].set_ylim(-0.6, len(series) - 0.4)
    axes[2].set_ylabel("pump on")
    category_axis(axes[2])
    axes[2].set_xlabel("time (s)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    header(fig, f"V4  Cup-tip path on held-out demo {episode_name(e)}")
    save(fig, OUT / "V4_cup_path.png")

    # ---- V5: cross-version transfer matrix -----------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    cells = []
    for i, f in enumerate(FAMILIES):
        sel = lambda tr: js[(js.family == f) & (js.trained_on == tr) & (js.split == "v3d") & (js["mode"] == "10")  # noqa: E731
                            & (js.step == STEP[(f, tr)])].err.min()
        v3d_v4, v3d_v3 = sel("V4"), sel("V3")
        v4_v4 = tab[(tab.family == f) & (tab.trained_on == "V4")].mae_deg.max()
        v4_v3 = tab[(tab.family == f) & (tab.trained_on == "V3")].mae_deg.max()
        cells.append((f, v3d_v3, v4_v3, v3d_v4, v4_v4))
    labels = ["V3 model\non V3 test", "V3 model\non V4 test", "V4 model\non V3 test", "V4 model\non V4 test"]
    xs = np.arange(4)
    ww = 0.26
    for i, (f, *vals) in enumerate(cells):
        bars = ax.bar(xs + (i - 1) * ww, vals, ww, color=FAMILY_COLOUR[f], label=f)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs, labels, fontsize=8.8)
    ax.set_ylabel("joint error (deg)")
    quiet_grid(ax, "y")
    ax.legend(loc="upper left")
    header(fig, "V5  Transfer between V3 and V4 setups")
    save(fig, OUT / "V5_transfer.png")

    # ---- V6: generalisation gap and speed ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.35})
    ax = axes[0]
    for i, f in enumerate(FAMILIES):
        g = js[(js.family == f) & (js.trained_on == "V4") & (js["mode"] == "10")]
        last = g.step.max()
        tr = g[(g.split == "train") & (g.step == last)].err
        va = g[(g.split == "v4val") & (g.step == last)].err
        if len(tr) and len(va):
            ax.plot([i, i], [tr.item(), va.item()], color=NEUTRAL, lw=2, zorder=1)
            ax.scatter([i], [tr.item()], s=50, color="white", edgecolor=FAMILY_COLOUR[f], lw=1.6, zorder=3)
            ax.scatter([i], [va.item()], s=56, color=FAMILY_COLOUR[f], edgecolor="white", zorder=3)
            ax.text(i + 0.08, va.item(), f"{va.item():.2f}", fontsize=8.5, va="center")
            ax.text(i + 0.08, tr.item(), f"{tr.item():.2f}", fontsize=8.5, va="center", color=INK2)
    ax.set_xticks(range(3), FAMILIES)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("joint error (deg)")
    quiet_grid(ax, "y")
    ax.set_title("(a) Training demos (hollow) vs held-out (filled)")
    ax = axes[1]
    for lab in order:
        fam, trained = MODELS[lab][2], MODELS[lab][1]
        if trained != "V4":
            continue
        r = tab[tab.model == lab]
        ms = pe[pe.model == lab].mac_replan_ms.median()
        ax.scatter([ms], [r.mae_deg.item()], s=70, color=FAMILY_COLOUR[fam], edgecolor="white", zorder=3)
        ax.text(ms * 1.08, r.mae_deg.item(), fam, fontsize=9, va="center")
    ax.set_xscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("re-plan time on the Mac (ms, log)")
    ax.set_ylabel("held-out joint error (deg)")
    ax.set_ylim(0, None)
    quiet_grid(ax, "y")
    ax.set_title("(b) Accuracy vs speed, V4 models")
    header(fig, "V6  Generalisation gap and speed")
    save(fig, OUT / "V6_gap_speed.png")

    # ---- captions --------------------------------------------------------------------------------------------
    n_ep = pe.episode.nunique()
    t4 = tab[tab.trained_on == "V4"].set_index("family")
    t3 = tab[tab.trained_on == "V3"].set_index("family")
    caps = {
        "V1_validation_curve.png":
            f"Joint error (J1–J5, mean absolute, degrees) on the {n_ep} held-out V4 demonstrations "
            f"({', '.join(VAL_NAMES)}; never trained on) at every saved checkpoint, re-planning every 10 frames, "
            f"scored on the training GPU. Models trained on V4 A–K (57 demonstrations). Dashed lines: the best V3 "
            f"model of each family replayed on the same demonstrations.",
        "V2_heldout_accuracy.png":
            f"(a) Held-out V4 joint error, V3-trained (grey) vs V4-trained models, frame-by-frame replay on the Mac. "
            f"(b) Error per joint for the V4 models. (c) Pump switches the demonstrations did not have, with the arm's "
            f"current hysteresis and with a 2 s minimum on-time. Diffusion is sampled with 10 DDIM steps.",
        "V3_per_demo.png":
            f"Joint error (top) and suction-cup tip error ±0.5 s around the grasp (bottom) for every held-out "
            f"demonstration. Solid: V4-trained models; dashed: V3-trained; dotted: V3 + recovered V1/V2.",
        "V4_cup_path.png":
            f"Suction-cup tip reach and height from forward kinematics of the commanded joints on held-out "
            f"demonstration {episode_name(e)}, the one with the largest grasp error for the best V4 model "
            f"({MODELS[best][2]}). Bottom: pump state under the arm's current switching rule.",
        "V5_transfer.png":
            "Joint error of each family's model on its own setup's held-out test and on the other setup's. "
            "V3 test = V3 recording D (3 demonstrations), V4 test = V4 " + ", ".join(VAL_NAMES) + f" ({n_ep}). "
            "Checkpoints: SmolVLA 20k, ACT V3 15k / V4 20k, Diffusion 20k (the deploy copies). "
            "V3-test numbers come from the training-GPU replay, V4-test numbers from the Mac replay "
            "(Diffusion there sampled with 10 DDIM steps).",
        "V6_gap_speed.png":
            "(a) Joint error on three training demonstrations (hollow) and on the held-out V4 demonstrations (filled), "
            "last checkpoint, training-GPU replay. (b) Held-out error against median re-plan time on the station Mac.",
    }
    summary = [f"| {f} | {t3.mae_deg.get(f, np.nan):.2f} | {t4.mae_deg.get(f, np.nan):.2f} | "
               f"{t4.tip_mm_grasp.get(f, np.nan):.1f} | {t4.pump_extra_hold0.get(f, np.nan):.0f} / "
               f"{t4.pump_extra_hold2.get(f, np.nan):.0f} |" for f in FAMILIES]
    text = ("# V4 validation figures\n\nHeld-out test set: V4 " + ", ".join(VAL_NAMES) + f" ({n_ep} demonstrations, "
            "never in training). Training set: V4 A–K (57). Numbers below are from the Mac replay "
            "(`summary.csv`, `per_episode.csv`); per-checkpoint GPU scores are in `scores_by_checkpoint.csv`.\n\n"
            "| family | V3 model, joint err ° | V4 model, joint err ° | V4 grasp cup-tip mm | V4 extra pump switches (current / 2 s min-on) |\n"
            "|---|---|---|---|---|\n" + "\n".join(summary) + "\n\n"
            + "\n\n".join(f"## {k[:2]}\n![{k}]({k})\n\n{v}" for k, v in caps.items()) + "\n")
    (OUT / "FIGURES.md").write_text(text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
