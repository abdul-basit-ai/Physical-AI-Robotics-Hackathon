#!/usr/bin/env python3
"""Check, merge and fix the V4 recordings into train / val / all training sets.

    ../IMECHackathon2026/.venv/bin/python build_v4.py --check       # checks only, writes nothing
    ../IMECHackathon2026/.venv/bin/python build_v4.py               # checks, then builds every split
    ../IMECHackathon2026/.venv/bin/python build_v4.py --recipe v4_recipe.json --only all

The recipe (default: v4_recipe.json next to this script) lists the exact source recordings of
each split. When new data comes, add the new recordings to the recipe ("train" and "all", or a
new split) and rebuild; continue training from the last checkpoint with run_experiments.py.

For each split S it writes merged/apple_<S> (raw merge) and merged/apple_<S>_fix8 (action lead 8,
wrist held, one task text: prepare_dataset.py), and stores the recipe in the dataset's meta/.
Recordings are read only; empty (aborted) LeLab folders are refused.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from build_v10 import LIMITS, load_joints, report

HOME = Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache/huggingface/lerobot"))
HERE = Path(__file__).resolve().parent


def load_state(root):
    return np.concatenate([np.stack(pq.read_table(f, columns=["observation.state"])["observation.state"].to_pylist())
                           for f in sorted((root / "data").rglob("*.parquet"))])


def pump_on_pose(state):
    """Mean joint pose at the frames where the pump switches on (the grasp)."""
    on = np.flatnonzero((state[1:, 6] > 0.5) & (state[:-1, 6] <= 0.5)) + 1
    return state[on, :6].mean(0) if len(on) else None, len(on)


def check(recipe):
    ok = True
    val, train = set(recipe["splits"]["v4_val"]), set(recipe["splits"]["v4_train"])
    if val & train:
        print("FAIL: in both train and val:", sorted(val & train))
        ok = False
    v3 = sorted((HOME / recipe["user"]).glob("apple_v3_*"))
    v3_joints = load_joints(v3)
    v3_grasp = np.nanmean([p for p, _ in (pump_on_pose(load_state(r)) for r in v3) if p is not None], 0)
    lo, hi = np.percentile(v3_joints, 1, 0), np.percentile(v3_joints, 99, 0)
    np.set_printoptions(precision=0, suppress=True)
    print(f"V3 reference: {len(v3)} recordings; 1-99 pct joint range lo {lo} hi {hi}")
    print(f"V3 grasp pose {v3_grasp}")
    names = sorted(set().union(*recipe["splits"].values()))
    for name in names:
        root = HOME / recipe["user"] / name
        info = json.loads((root / "meta/info.json").read_text())
        if info["total_episodes"] == 0:
            print(f"FAIL {name}: empty recording")
            ok = False
            continue
        s = load_state(root)
        jumps = (np.abs(np.diff(s[:, :6], axis=0)) > 300).sum()
        outside = ((s[:, :6] < lo - 30) | (s[:, :6] > hi + 30)).mean(0) * 100
        grasp, n_on = pump_on_pose(s)
        dgrasp = np.abs(grasp - v3_grasp) if grasp is not None else None
        bad = jumps > 0 or outside.max() > 2 or n_on < info["total_episodes"] or (dgrasp is not None and dgrasp[:5].max() > 60)
        ok &= not bad
        print(f"{'FAIL' if bad else 'ok  '} {name:38s} eps {info['total_episodes']} frames {info['total_frames']:5d} "
              f"jumps {jumps} %>30° outside V3 {outside.max():.1f} pump-ons {n_on} "
              f"|grasp-V3| {dgrasp if dgrasp is None else dgrasp.round(0)}")
    for split, members in recipe["splits"].items():
        print(f"split {split}: {len(members)} recordings")
        report(split, load_joints([HOME / recipe["user"] / m for m in members]))
    return ok


def build(recipe, split):
    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_tools import merge_datasets

    raw, fixed = f"merged/apple_{split}", f"merged/apple_{split}_fix8"
    if (HOME / raw).exists() or (HOME / fixed).exists():
        raise SystemExit(f"{raw} or {fixed} already exists; delete it yourself or rename the split")
    roots = [HOME / recipe["user"] / m for m in recipe["splits"][split]]
    datasets = [LeRobotDataset(repo_id=f"{recipe['user']}/{r.name}", root=r) for r in roots]
    merged = merge_datasets(datasets, output_repo_id=raw, output_dir=HOME / raw)
    print(f"{raw}: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames")
    subprocess.run([sys.executable, str(HERE / "prepare_dataset.py"), raw, fixed, "--k", str(recipe["k"]),
                    "--wrist", str(recipe["wrist"])], check=True)
    note = {**recipe, "split": split, "sources": recipe["splits"][split]}
    (HOME / fixed / "meta/data_recipe.json").write_text(json.dumps(note, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", default=str(HERE / "v4_recipe.json"))
    ap.add_argument("--check", action="store_true", help="run the checks only")
    ap.add_argument("--only", nargs="*", help="build only these splits")
    ap.add_argument("--force", action="store_true", help="build even if checks fail")
    args = ap.parse_args()
    recipe = json.loads(Path(args.recipe).read_text())
    ok = check(recipe)
    print("CHECKS", "PASSED" if ok else "FAILED")
    if args.check:
        return
    if not ok and not args.force:
        raise SystemExit("checks failed; nothing built")
    for split in args.only or recipe["splits"]:
        build(recipe, split)


if __name__ == "__main__":
    main()
