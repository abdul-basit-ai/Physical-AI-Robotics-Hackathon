"""Replay metrics and research plots from the replay arrays, used by v4_analysis.py."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FPS = 30
ROLLOUT_CAP = 2.0 / 0.3  # deg/s per joint: 2 deg per command, one command every 0.3 s (mecharm270.py)
JOINTS = ["J1 base", "J2 shoulder", "J3 elbow", "J4 forearm roll", "J5 wrist bend", "J6 cup roll"]


PUMP_ON, PUMP_OFF = 0.6, 0.4  # rollout hysteresis (mecharm270.py), as in eval_replay.py
WINDOW = FPS // 2  # +/- 0.5 s around the demonstration's grasp / release frame = "task-critical" segment
# Joint origins (xyz, rpy) of mecharm_270_m5.urdf, joint1..joint6; every joint turns about its local z.
# Firmware angles map 1:1 to these joints (MechArm3DView.tsx checked it against the robot's get_coords).
URDF_CHAIN = [((0, 0, 0.1), (0, 0, 0)), ((0, 0, 0.038), (-1.5708, 0, 0)), ((0, -0.1, 0), (0, 0, 0)),
              ((0.108, -0.005, -0.001), (0, 1.5708, 0)), ((-0.001, 0, 0), (0, -1.5708, 0)), ((0.06, 0, 0), (0, 1.5708, 0))]
CUP_TIP = 0.045  # m along link6 z: flange_to_suction_cup 0.005 + cup length 0.04 (mecharm_270_m5_suction.urdf)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def cup_tip_mm(q):
    """Suction-cup tip position (mm, robot base frame) for joint angles q (..., >=6) in degrees."""
    q = np.radians(np.asarray(q, dtype=float)[..., :6])
    m = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
    for j, (xyz, rpy) in enumerate(URDF_CHAIN):
        fixed = np.eye(4)
        fixed[:3, :3], fixed[:3, 3] = _rpy(*rpy), xyz
        rot = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
        c, s = np.cos(q[..., j]), np.sin(q[..., j])
        rot[..., 0, 0], rot[..., 0, 1], rot[..., 1, 0], rot[..., 1, 1] = c, -s, s, c
        m = m @ fixed @ rot
    return (m @ np.array([0, 0, CUP_TIP, 1.0]))[..., :3] * 1000


def pump_states(level):
    out, on = [], False
    for v in level:
        on = True if v >= PUMP_ON else False if v <= PUMP_OFF else on
        out.append(on)
    return np.array(out)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def phases(pump_on):
    """approach (before first pump on), carry (pump on .. last pump on), return (after)."""
    idx = np.flatnonzero(pump_on)
    t = np.arange(len(pump_on))
    if not len(idx):
        return np.full(len(pump_on), "approach")
    return np.where(t < idx[0], "approach", np.where(t <= idx[-1], "carry", "return"))


def dtw(a, b):
    """Dynamic-time-warping distance (mean deg per matched step) between two (T, D) trajectories."""
    n, m = len(a), len(b)
    cost = np.abs(a[:, None, :] - b[None, :, :]).mean(-1)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0
    steps = np.zeros((n + 1, m + 1))
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            k = np.argmin((acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]))
            pi, pj = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            acc[i, j] = cost[i - 1, j - 1] + acc[pi, pj]
            steps[i, j] = steps[pi, pj] + 1
    return acc[n, m] / steps[n, m]


def data_plots(npz, plots):
    d = np.load(npz)
    s, sets, ep = d["state"], d["set"], d["episode"]
    order = sorted(set(sets), key=lambda x: (x[0], len(x)))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for j, ax in enumerate(axes.flat):
        ax.boxplot([s[sets == k, j] for k in order], tick_labels=order, showfliers=False)
        ax.set(title=JOINTS[j], ylabel="deg")
        ax.grid(alpha=0.3)
        if j in (3, 5):
            ax.set_facecolor("#fff4e0")
    fig.suptitle("Joint angles per recording set (D = held out). Shaded: joints used very differently across sets")
    _save(fig, plots / "data_joint_ranges_by_set.png")

    rows = []
    for (k, e) in sorted({(a, b) for a, b in zip(sets, ep)}):
        m = (sets == k) & (ep == e)
        pump = s[m, 6] > 0.5
        on = np.flatnonzero(pump)
        speed = np.abs(s[m][FPS:, :5] - s[m][:-FPS, :5]).max(1)
        rows.append({"set": k, "episode": int(e), "length_s": m.sum() / FPS,
                     "pump_on_s": on[0] / FPS if len(on) else np.nan,
                     "pump_off_s": (on[-1] + 1) / FPS if len(on) and on[-1] + 1 < m.sum() else np.nan,
                     "share_faster_than_rollout": float((speed > ROLLOUT_CAP).mean())})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, k in enumerate(order):
        g = t[t.set == k]
        ax.scatter(g.pump_on_s, [i] * len(g), marker=">", s=60, color="tab:green", label="pump on" if i == 0 else None)
        ax.scatter(g.pump_off_s, [i] * len(g), marker="<", s=60, color="tab:red", label="pump off" if i == 0 else None)
    ax.set_yticks(range(len(order)), order)
    ax.set(title="Pump timing per demonstration (one marker per episode; all episodes are 30 s)", xlabel="seconds into episode")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, plots / "data_pump_timing.png")

    sp = []
    for (k, e) in sorted({(a, b) for a, b in zip(sets, ep)}):
        m = (sets == k) & (ep == e)
        sp.append(np.abs(s[m][FPS:, :5] - s[m][:-FPS, :5]).max(1))
    sp = np.concatenate(sp)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(sp, bins=80, range=(0, 60), color="tab:blue", alpha=0.8)
    ax.axvline(ROLLOUT_CAP, color="tab:red", lw=2, label=f"rollout cap {ROLLOUT_CAP:.1f} deg/s")
    ax.set(title=f"Fastest-joint speed in the demos (1 s windows): {100 * (sp > ROLLOUT_CAP).mean():.0f}% above what rollout can follow",
           xlabel="deg/s", ylabel="frames")
    ax.legend()
    _save(fig, plots / "data_speed_vs_rollout_cap.png")
    return t


def model_plots(files, plots):
    summary, horizon = [], {}
    for f in files:
        label = f.stem
        d = np.load(f, allow_pickle=True)
        P, A, S, E = d["preds"], d["actions"], d["states"], d["episode"]
        eps = np.unique(E)
        # trajectory overlay
        fig, axes = plt.subplots(6, len(eps), figsize=(5 * len(eps), 13), sharex="col")
        axes = np.atleast_2d(axes).reshape(6, len(eps))
        for c, e in enumerate(eps):
            m = E == e
            t = np.arange(m.sum()) / FPS
            for j in range(5):
                ax = axes[j, c]
                ax.plot(t, A[m, j], color="k", lw=1.4, label="demonstration target")
                ax.plot(t, P[m, j], color="tab:orange", lw=1.1, label="policy (replay)")
                ax.set_ylabel(JOINTS[j], fontsize=8)
                ax.grid(alpha=0.3)
            ax = axes[5, c]
            ax.step(t, A[m, 6] > 0.5, color="k", where="post", label="demo pump")
            ax.step(t, P[m, 6] > 0.5, color="tab:orange", where="post", label="policy pump")
            ax.set(ylabel="pump", xlabel="s")
            axes[0, c].set_title(f"D episode {e}")
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"{label}: held-out D, policy re-planning every 10 frames vs demonstration")
        _save(fig, plots / f"traj_{label}.png")
        # open-loop error vs horizon
        starts, chunks = d["chunk_start"], d["chunks"]
        H = chunks.shape[1]
        err = np.full((len(starts), H), np.nan)
        for i, st in enumerate(starts):
            n = min(H, len(A) - st)
            same = E[st:st + n] == E[st]
            n = int(np.argmin(same)) if not same.all() else n
            err[i, :n] = np.abs(chunks[i, :n, :5] - A[st:st + n, :5]).mean(1)
        horizon[label] = np.nanmean(err, 0)
        # phases and DTW
        row = {"model": label, "step": str(d["step"])}
        for e in eps:
            m = E == e
            ph = phases(A[m, 6] > 0.5)
            er = np.abs(P[m, :5] - A[m, :5]).mean(1)
            for p in ("approach", "carry", "return"):
                if (ph == p).any():
                    row.setdefault(p, []).append(er[ph == p].mean())
            row.setdefault("dtw", []).append(dtw(P[m, :5][::3], A[m, :5][::3]))
        for k in ("approach", "carry", "return", "dtw"):
            row[k] = float(np.mean(row[k])) if k in row else np.nan
        row["err"] = float(np.abs(P[:, :5] - A[:, :5]).mean())
        inf = d["infer_s"] * 1000
        row["replan_ms_mac"] = float(np.percentile(inf, 95))
        summary.append(row)
    if horizon:
        fig, ax = plt.subplots(figsize=(9, 5))
        for label, h in horizon.items():
            ax.plot(np.arange(len(h)) / FPS, h, label=label)
        ax.axvline(10 / FPS, color="grey", ls="--", lw=1, label="10-frame re-plan")
        ax.set(title="Open-loop error vs how far ahead in the predicted chunk (held-out D)",
               xlabel="seconds ahead", ylabel="joint 1-5 error (deg)")
        ax.grid(alpha=0.3)
        ax.legend()
        _save(fig, plots / "eval_error_vs_chunk_horizon.png")
        t = pd.DataFrame(summary).set_index("model")
        fig, ax = plt.subplots(figsize=(9, 5))
        t[["approach", "carry", "return"]].plot.bar(ax=ax)
        ax.set(title="Held-out D error by pick phase (approach = before pump on, carry = pump on, return = after release)",
               ylabel="joint 1-5 error (deg)")
        ax.grid(alpha=0.3, axis="y")
        _save(fig, plots / "eval_error_by_phase.png")
    return pd.DataFrame(summary)


def _switch_frames(on):
    d = np.diff(on.astype(int))
    return [(i + 1, +1) for i in np.flatnonzero(d == 1)] + [(i + 1, -1) for i in np.flatnonzero(d == -1)]


def episode_metrics(P, A, S):
    """Research metrics for one held-out episode (P = policy actions, A = demo actions, S = demo states)."""
    err = np.abs(P[:, :5] - A[:, :5])
    tip_p, tip_a = cup_tip_mm(P[:, :6] * [1, 1, 1, 1, 1, 0]), cup_tip_mm(A[:, :6] * [1, 1, 1, 1, 1, 0])
    tip = np.linalg.norm(tip_p - tip_a, axis=1)
    demo_on, pol_on = A[:, 6] > 0.5, pump_states(P[:, 6])
    on = np.flatnonzero(demo_on)
    r = {"mae_deg": err.mean(), "rmse_deg": np.sqrt((err ** 2).mean()), "tip_mm": tip.mean(),
         "tip_mm_p90": np.percentile(tip, 90)}
    for j in range(5):
        r[f"rmse_j{j + 1}"] = np.sqrt((err[:, j] ** 2).mean())
    # Task-critical segments: +/-0.5 s around where the demonstrator switched the pump on (cup on the apple)
    # and off (apple over the box). Cowling 2026 (arXiv 2611.00283) cites work finding error restricted to
    # such segments tracks rollout success better than whole-episode error.
    grasp = on[0] if len(on) else None
    release = on[-1] + 1 if len(on) and on[-1] + 1 < len(A) else None
    for key, f in (("grasp", grasp), ("release", release)):
        if f is None:
            r[f"tip_mm_{key}"] = r[f"deg_{key}"] = np.nan
            continue
        w = slice(max(0, f - WINDOW), f + WINDOW + 1)
        r[f"tip_mm_{key}"], r[f"deg_{key}"] = tip[w].mean(), err[w].mean()
    # Pump: first switch-on and last switch-off timing (ms), and switch precision / recall within 3 s.
    pol = np.flatnonzero(pol_on)
    r["pump_on_ms"] = (pol[0] - grasp) / FPS * 1000 if grasp is not None and len(pol) else np.nan
    r["pump_off_ms"] = ((pol[-1] + 1) - release) / FPS * 1000 if release is not None and len(pol) and pol[-1] + 1 < len(A) else np.nan
    true, got = _switch_frames(demo_on), _switch_frames(pol_on)
    left, hit = list(got), 0
    for t, sign in true:
        near = [g for g in left if g[1] == sign and abs(g[0] - t) <= 3 * FPS]
        if near:
            left.remove(min(near, key=lambda g: abs(g[0] - t)))
            hit += 1
    r["pump_precision"] = hit / len(got) if got else np.nan
    r["pump_recall"] = hit / len(true) if true else np.nan
    # Initiation: Cowling 2026 found "arm never leaves its rest pose" the most common real failure, and one a
    # replay of demonstrations cannot show. Proxy here: first frame where the policy commands >2 deg away from
    # the current state, minus the same for the demonstration. Teacher-forced, so only gross stalls show.
    cmd_p, cmd_a = np.abs(P[:, :5] - S[:, :5]).max(1), np.abs(A[:, :5] - S[:, :5]).max(1)
    fp, fa = np.flatnonzero(cmd_p > 2.0), np.flatnonzero(cmd_a > 2.0)
    r["starts"] = bool(len(fp) and fp[0] <= (fa[0] if len(fa) else 0) + 3 * FPS)
    r["start_delay_s"] = (fp[0] - fa[0]) / FPS if len(fp) and len(fa) else np.nan
    r["first_cmd_deg"] = cmd_p[:FPS].max()
    # Smoothness: mean |second difference| of the commanded joints (deg/frame^2), and the jump at re-plan frames.
    r["jerk"] = np.abs(np.diff(P[:, :5], 2, axis=0)).mean()
    r["jerk_demo"] = np.abs(np.diff(A[:, :5], 2, axis=0)).mean()
    step = np.abs(np.diff(P[:, :5], axis=0)).max(1)
    replan = (np.arange(1, len(P)) % 10) == 0
    r["replan_jump_deg"], r["step_deg"] = step[replan].mean(), step[~replan].mean()
    return r, tip_p, tip_a


def research_plots(files, plots):
    """Per-episode research metrics for every replayed model, with mean +/- std over the held-out episodes."""
    rows, tips = [], {}
    for f in files:
        d = np.load(f, allow_pickle=True)
        P, A, S, E = d["preds"], d["actions"], d["states"], d["episode"]
        for e in np.unique(E):
            m = E == e
            r, tp, ta = episode_metrics(P[m], A[m], S[m])
            rows.append({"model": f.stem, "episode": int(e), **r})
            tips[(f.stem, int(e))] = (tp, ta, A[m, 6] > 0.5)
    t = pd.DataFrame(rows)
    models = list(dict.fromkeys(t.model))
    g = t.drop(columns="episode").groupby("model", sort=False)
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)

    def bars(cols, names, title, ylabel, name, ref=None):
        fig, ax = plt.subplots(figsize=(10, 5))
        w = 0.8 / len(cols)
        x = np.arange(len(models))
        for i, (c, n) in enumerate(zip(cols, names)):
            ax.bar(x + i * w, mean.loc[models, c], w, yerr=std.loc[models, c], capsize=3, label=n)
            for k, mdl in enumerate(models):  # individual episodes as dots
                v = t[t.model == mdl][c]
                ax.scatter([x[k] + i * w] * len(v), v, color="k", s=10, zorder=3)
        if ref is not None:
            ax.axhline(ref[0], color="grey", ls="--", lw=1, label=ref[1])
        ax.set_xticks(x + w * (len(cols) - 1) / 2, models)
        ax.set(title=title, ylabel=ylabel)
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
        _save(fig, plots / name)

    n = t.groupby("model").size().max()
    bars(["tip_mm", "tip_mm_grasp", "tip_mm_release"], ["whole episode", "grasp (+/-0.5 s)", "release (+/-0.5 s)"],
         f"Held-out D: suction-cup tip position error from URDF kinematics (mean +/- std over {n} episodes; dots = episodes)",
         "cup tip error (mm)", "eval_cup_tip_error_mm.png", ref=(35, "about one apple radius (35 mm)"))
    bars(["rmse_j1", "rmse_j2", "rmse_j3", "rmse_j4", "rmse_j5"], [JOINTS[j] for j in range(5)],
         "Held-out D: per-joint RMSE (mean +/- std over episodes)", "RMSE (deg)", "eval_per_joint_rmse.png")
    bars(["pump_on_ms", "pump_off_ms"], ["pump on - demo (grasp)", "pump off - demo (release)"],
         "Held-out D: pump timing error, signed (negative = policy switches early)", "ms", "eval_pump_timing_ms.png",
         ref=(0, "demo timing"))
    bars(["jerk", "jerk_demo"], ["policy", "demonstration"],
         "Smoothness: mean |second difference| of commanded joints (lower = smoother)", "deg / frame^2",
         "eval_smoothness.png")

    # Top view of the cup tip, demo vs policy, one panel per model x episode.
    eps = sorted({e for _, e in tips})
    fig, axes = plt.subplots(len(models), len(eps), figsize=(4.2 * len(eps), 4 * len(models)), squeeze=False)
    for i, mdl in enumerate(models):
        for c, e in enumerate(eps):
            ax = axes[i, c]
            if (mdl, e) not in tips:
                ax.axis("off")
                continue
            tp, ta, on = tips[(mdl, e)]
            ax.plot(ta[:, 0], ta[:, 1], "k-", lw=1.4, label="demonstration")
            ax.plot(tp[:, 0], tp[:, 1], "-", color="tab:orange", lw=1.1, label="policy")
            idx = np.flatnonzero(on)
            if len(idx):
                ax.plot(*ta[idx[0], :2], "go", ms=8, label="demo grasp")
                ax.plot(*ta[idx[-1], :2], "rs", ms=8, label="demo release")
            ax.set(title=f"{mdl}  D ep {e}", xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Suction-cup tip from above (robot base frame), held-out D. Policy = its commanded target while the demo is replayed (teacher-forced), not a closed-loop path")
    _save(fig, plots / "eval_cup_tip_topview.png")
    return t
