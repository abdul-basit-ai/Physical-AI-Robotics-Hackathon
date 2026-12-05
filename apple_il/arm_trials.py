#!/usr/bin/env python3
"""Real-arm trial sheet: the measurement that decides which policy works (offline replay error does not).

    python arm_trials.py template           # writes results/arm_trials.csv with the columns, if missing
    python arm_trials.py summary [CSV]      # table + plot

One row per attempt. Stage columns are 0/1 and cumulative (a stage counts only if the ones before it did):
started    the arm left its rest pose within 10 s (Cowling 2026: "never leaving its rest pose" was the most
           common failure on a low-cost arm and is invisible offline, so it is reported on its own)
reached    the cup touched the target apple
grasped    the pump held the apple (it moved with the cup)
detached   the apple came off the tree / magnet
in_box     the apple was released inside the box   -> full success
wrong_apple  1 if it went for or picked an apple that was not the target (selectivity)
condition  "ID" = tree and apple places as in the training demos; "moved_tree", "new_position",
           "lighting", ... = out-of-distribution variations. Report them separately.
failure_mode one of: none, never_started, missed_apple, no_suction, dropped, wrong_apple, collision,
           timeout, safety_stop, other
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).parent
SHEET = here / "results/arm_trials.csv"
COLUMNS = ["date", "model", "checkpoint", "condition", "trial", "target", "started", "reached", "grasped",
           "detached", "in_box", "wrong_apple", "time_s", "failure_mode", "notes"]
STAGES = ["started", "reached", "grasped", "detached", "in_box"]


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes in n trials (sensible for small n, unlike k/n +/- ...)."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def summary(csv=SHEET, plots=here / "results/plots"):
    t = pd.read_csv(csv)
    if t.empty:
        return None
    for c in STAGES + ["wrong_apple"]:
        t[c] = t[c].fillna(0).astype(int)
    for a, b in zip(STAGES, STAGES[1:]):  # stages are cumulative
        t[b] = t[b] * t[a]
    rows = []
    for (model, ckpt, cond), g in t.groupby(["model", "checkpoint", "condition"], dropna=False):
        n, k, s = len(g), int(g.in_box.sum()), int(g.started.sum())
        lo, hi = wilson(k, n)
        row = {"model": model, "checkpoint": ckpt, "condition": cond, "trials": n,
               "success": k / n, "ci95_low": lo, "ci95_high": hi,
               "started": s / n, "success_if_started": k / s if s else np.nan,
               "stage_score": g[STAGES[1:]].mean(axis=1).mean(),  # 0.25 per reached/grasped/detached/in_box stage
               "wrong_apple": g.wrong_apple.mean(),
               "time_s_median_success": g.loc[g.in_box == 1, "time_s"].median()}
        for st in STAGES[1:]:
            row[f"{st}_rate"] = g[st].mean()
        row["failures"] = "; ".join(f"{m} {c}" for m, c in g.failure_mode.fillna("").value_counts().items() if m and m != "none")
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(csv.with_name("arm_trials_summary.csv"), index=False)

    import matplotlib.pyplot as plt

    plots.mkdir(parents=True, exist_ok=True)
    labels = [f"{r.model}@{r.checkpoint}\n{r.condition} (n={r.trials})" for r in out.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(out))
    axes[0].bar(x, out.success, yerr=[out.success - out.ci95_low, out.ci95_high - out.success], capsize=4)
    axes[0].set(title="Real arm: full success rate with 95% Wilson interval", ylabel="apples in box / trials", ylim=(0, 1))
    w = 0.8 / len(STAGES)
    for i, st in enumerate(STAGES):
        col = "started" if st == "started" else f"{st}_rate"
        axes[1].bar(x + i * w, out[col], w, label=st)
    axes[1].set(title="Real arm: how far each attempt got (cumulative stages)", ylim=(0, 1))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(x + (0 if ax is axes[0] else w * 2), labels, fontsize=7)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(plots / "arm_trials.png", dpi=130)
    plt.close(fig)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "template":
        SHEET.parent.mkdir(exist_ok=True)
        if not SHEET.exists():
            SHEET.write_text(",".join(COLUMNS) + "\n")
        print(SHEET)
    else:
        res = summary(Path(sys.argv[2]) if len(sys.argv) > 2 else SHEET)
        print("no trials yet" if res is None else res.to_string(index=False))
