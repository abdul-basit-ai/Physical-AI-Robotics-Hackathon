#!/usr/bin/env python3
"""Build merged/apple_v10: V1 + V2 with their joint calibration corrected, plus V3.

V1 (apple_v1_*) and V2 (apple_v2_*) were recorded with a wrong MechArm joint zero, so
each joint reading is the true angle shifted by a fixed amount. This script adds a
per-joint offset to observation.state and action (joints 1-6 only; pump untouched),
wraps the result to [-180, 180), and merges the corrected copies with V3.

The source datasets are never modified: they are copied to a staging folder first,
and the merge only reads V3.

    ../IMECHackathon2026/.venv/bin/python build_v10.py \
        --v1="180,90,115,0,110,0" --v2="180,90,115,0,110,0"
    (keep the '=': without it a value starting with '-' is read as an option)

    # rough starting guess only (aligns average poses with V3; NOT a measurement):
    ../IMECHackathon2026/.venv/bin/python build_v10.py --estimate

How to measure an offset: put the arm in a pose seen in a V1/V2 episode, read the
joint angles now (correct calibration), and subtract the V1/V2 reading for that pose.
offset = correct_angle - old_reading  (wrapped to [-180, 180)).
"""
import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HOME = Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache/huggingface/lerobot"))
USER = os.environ.get("HF_USER", "your-hf-username")
GROUPS = {"v1": "apple_v1_*", "v2": "apple_v2_*", "v3": "apple_v3_*"}
# Configured limits from the MechArm adapter (soft; V3 itself slightly exceeds a few).
LIMITS = np.array([(-160, 160), (-75, 90), (-175, 45), (-155, 155), (-100, 100), (-180, 180)])
KEYS = ("observation.state", "action")
QUANTILES = (1, 10, 50, 90, 99)


def wrap(x):
    return (x + 180.0) % 360.0 - 180.0


def sources(group):
    return sorted(p for p in (HOME / USER).glob(GROUPS[group]) if (p / "meta/info.json").exists())


def load_joints(roots):
    return np.concatenate([
        np.stack(pq.read_table(f, columns=["observation.state"])["observation.state"].to_pylist())[:, :6]
        for r in roots for f in sorted((r / "data").rglob("*.parquet"))
    ])


def circmean(x):
    r = np.radians(x)
    return np.degrees(np.arctan2(np.sin(r).mean(0), np.cos(r).mean(0)))


def parse_offsets(text):
    values = [float(v) for v in text.split(",")]
    if len(values) != 6:
        raise SystemExit(f"need 6 comma-separated joint offsets, got {text!r}")
    return np.array(values)


def stat_block(x):
    out = {"min": x.min(0), "max": x.max(0), "mean": x.mean(0), "std": x.std(0)}
    for q in QUANTILES:
        out[f"q{q:02d}"] = np.quantile(x, q / 100, axis=0)
    return out


def correct_copy(src, dst, offsets, signs=np.ones(6)):
    """Copy one dataset to dst and correct its joints there (true = sign*raw + offset)."""
    shutil.copytree(src, dst)
    everything = {k: [] for k in KEYS}
    per_episode = {k: {} for k in KEYS}
    for path in sorted((dst / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        episode = table["episode_index"].to_numpy()
        for key in KEYS:
            x = np.array(table[key].to_pylist(), dtype=np.float64)
            x[:, :6] = wrap(signs * x[:, :6] + offsets)
            i = table.schema.get_field_index(key)
            column = pa.array(x.astype(np.float32).tolist(), type=table.schema.field(i).type)
            table = table.set_column(i, table.schema.field(i), column)
            everything[key].append(x)
            for e in np.unique(episode):
                per_episode[key][int(e)] = x[episode == e]
        pq.write_table(table, path)

    # meta/episodes/*.parquet carries per-episode stats columns: recompute them.
    for path in sorted((dst / "meta/episodes").rglob("*.parquet")):
        df = pd.read_parquet(path)
        for key in KEYS:
            for row in df.index:
                block = stat_block(per_episode[key][int(df.at[row, "episode_index"])])
                for name, value in block.items():
                    col = f"stats/{key}/{name}"
                    if col in df.columns:
                        df.at[row, col] = value.astype(np.float64)
        df.to_parquet(path, index=False)

    # meta/stats.json: dataset-level stats.
    stats_path = dst / "meta/stats.json"
    stats = json.loads(stats_path.read_text())
    for key in KEYS:
        block = stat_block(np.concatenate(everything[key]))
        for name in stats[key]:
            if name in block:
                stats[key][name] = block[name].tolist()
    stats_path.write_text(json.dumps(stats, indent=4))
    return np.concatenate(everything["observation.state"])


def report(name, joints):
    np.set_printoptions(precision=1, suppress=True)
    jumps = (np.abs(np.diff(joints, axis=0)) > 300).sum(0)
    outside = ((joints < LIMITS[:, 0] - 5) | (joints > LIMITS[:, 1] + 5)).mean(0) * 100
    print(f"  {name:4s} 5th pct {np.percentile(joints, 5, 0)}")
    print(f"  {'':4s} 95th pct {np.percentile(joints, 95, 0)}")
    print(f"  {'':4s} ±180 jumps per joint {jumps}   % frames >5° outside limits {outside.round(1)}")
    return jumps.sum() == 0 and outside.max() < 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", help="6 offsets in degrees for V1, e.g. '180,90,115,0,110,0'")
    ap.add_argument("--v2", help="6 offsets in degrees for V2")
    ap.add_argument("--estimate", action="store_true", help="print a rough guess and exit")
    ap.add_argument("--output", default="merged/apple_v10")
    ap.add_argument("--no-v3", action="store_true", help="merge only corrected V1 + V2")
    ap.add_argument("--force", action="store_true", help="build even if checks fail")
    ap.add_argument("--per-recording", help="JSON of joint offsets recovered from video: "
                    "{recording: {offset: [6], sign: [6]}}; recordings not listed are left out")
    args = ap.parse_args()

    groups = {g: sources(g) for g in GROUPS}
    for g, roots in groups.items():
        print(f"{g}: {len(roots)} datasets")

    if args.estimate:
        ref = circmean(load_joints(groups["v3"]))
        for g in ("v1", "v2"):
            guess = wrap(ref - circmean(load_joints(groups[g])))
            print(f"{g} rough guess (average-pose alignment, not a measurement): "
                  f"{','.join(f'{v:.0f}' for v in guess)}")
        return

    per_rec = json.loads(Path(args.per_recording).read_text()) if args.per_recording else None
    if per_rec is None and not (args.v1 and args.v2):
        raise SystemExit("give offsets with --v1 and --v2, or --per-recording JSON (or --estimate for a rough guess)")

    out = HOME / args.output
    staging = HOME / "merged" / f"_staging_{out.name}"
    if out.exists():
        raise SystemExit(f"{out} already exists; delete it or choose --output")
    if staging.exists():
        shutil.rmtree(staging)  # only ever our own scratch copies

    if per_rec is None:
        offsets = {"v1": parse_offsets(args.v1), "v2": parse_offsets(args.v2)}
        record = {"v1": offsets["v1"].tolist(), "v2": offsets["v2"].tolist()}
    else:
        record = {"per_recording": per_rec}
    print("correcting copies in", staging)
    ok = True
    corrected = []
    for g in ("v1", "v2"):
        joints = []
        for src in groups[g]:
            if per_rec is not None:
                if src.name not in per_rec:
                    print(f"  skipping {src.name} (not in {args.per_recording})")
                    continue
                off, sign = np.array(per_rec[src.name]["offset"]), np.array(per_rec[src.name]["sign"])
            else:
                off, sign = offsets[g], np.ones(6)
            dst = staging / src.name
            joints.append(correct_copy(src, dst, off, sign)[:, :6])
            corrected.append(dst)
        if joints:
            ok &= report(g, np.concatenate(joints))
    report("v3", load_joints(groups["v3"]))
    if not ok and not args.force:
        raise SystemExit("checks failed (±180 jumps or joints outside limits): offsets look wrong. "
                         f"Nothing merged; staging copies left in {staging}. Use --force to merge anyway.")

    from lerobot.datasets import LeRobotDataset
    from lerobot.datasets.dataset_tools import merge_datasets

    roots = corrected + ([] if args.no_v3 else groups["v3"])
    datasets = [LeRobotDataset(repo_id=f"local/{r.name}", root=r) for r in roots]
    merged = merge_datasets(datasets, output_repo_id=args.output, output_dir=out)
    (out / "meta/v10_offsets.json").write_text(json.dumps(
        {**record, "sources": [str(r) for r in roots]}, indent=2))
    shutil.rmtree(staging)
    print(f"{args.output}: {merged.meta.total_episodes} episodes, {merged.meta.total_frames} frames")


if __name__ == "__main__":
    main()
