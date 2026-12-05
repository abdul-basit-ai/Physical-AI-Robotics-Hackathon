#!/usr/bin/env python3
"""Make a training copy of a hand-guided LeRobot dataset with three fixes.

    python prepare_dataset.py merged/apple_v3_abc merged/apple_v3_abc_fix8 --k 8

1. Lead: action[t] = state[t + k] inside each episode. In hand-guided data the
   recorded action equals the measured state, which teaches a policy to stand still.
2. Wrist roll: joint 6 only spins the suction cup about its own axis (URDF: the cup
   sits on link6's z axis, the joint-6 axis). It was left at very different angles in
   different sessions (-135 to +145 deg), which a policy reads as a "which session" cue.
   The action holds joint 6 at --wrist (deg) and the state's joint 6 is hidden from the
   policy by giving it a huge normalisation range (stats only, data unchanged).
3. One task text for every episode (LeLab stored the dataset name as the task),
   needed by language-conditioned policies such as SmolVLA.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TASK = "Pick the apple and place it in the box"
WRIST = 5   # index of joint 6
HIDE = 1e6  # normalisation range that maps any wrist angle to ~0

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("source")
ap.add_argument("output")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--wrist", type=float, default=0.0)
args = ap.parse_args()
home = Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache/huggingface/lerobot"))
src, dst = home / args.source, home / args.output
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("images", ".cache"))  # refuses to overwrite

all_actions = []
for path in sorted((dst / "data").rglob("*.parquet")):
    table = pq.read_table(path)
    state = np.array(table["observation.state"].to_pylist(), dtype=np.float32)
    episode = table["episode_index"].to_numpy()
    action = np.empty_like(state)
    for e in np.unique(episode):
        rows = np.flatnonzero(episode == e)
        action[rows] = state[rows[np.minimum(np.arange(len(rows)) + args.k, len(rows) - 1)]]
    action[:, WRIST] = args.wrist
    for name, values in (("action", action.tolist()), ("task_index", np.zeros(len(state), dtype=np.int64))):
        i = table.schema.get_field_index(name)
        table = table.set_column(i, table.schema.field(i), pa.array(values, type=table.schema.field(i).type))
    pq.write_table(table, path)
    all_actions.append(action)

pd.DataFrame({"task_index": [0]}, index=pd.Index([TASK], name="task")).to_parquet(dst / "meta/tasks.parquet")
for path in sorted((dst / "meta/episodes").rglob("*.parquet")):
    table = pq.read_table(path)
    i = table.schema.get_field_index("tasks")
    tasks = pa.array([[TASK]] * table.num_rows, type=table.schema.field(i).type)
    pq.write_table(table.set_column(i, table.schema.field(i), tasks), path)

info_path = dst / "meta/info.json"
info = json.loads(info_path.read_text())
info["total_tasks"] = 1
info_path.write_text(json.dumps(info, indent=4))

a = np.concatenate(all_actions)
stats_path = dst / "meta/stats.json"
stats = json.loads(stats_path.read_text())
for name in stats["action"]:
    if name in ("min", "max", "mean", "std"):
        stats["action"][name] = getattr(a, name)(axis=0).tolist()
    elif name.startswith("q"):
        stats["action"][name] = np.quantile(a, int(name[1:]) / 100, axis=0).tolist()
# Constant wrist action: unit range so it normalises to exactly 0 for every policy type.
for name, value in {"mean": args.wrist, "std": 1.0, "min": args.wrist - 1, "max": args.wrist + 1}.items():
    stats["action"][name][WRIST] = value
for name in stats["action"]:
    if name.startswith("q"):
        stats["action"][name][WRIST] = args.wrist - 1 if int(name[1:]) < 50 else args.wrist + 1 if int(name[1:]) > 50 else args.wrist
# Wrist state: a huge range normalises any angle to about 0, so the policy cannot rely on it.
s = stats["observation.state"]
s["mean"][WRIST], s["std"][WRIST], s["min"][WRIST], s["max"][WRIST] = 0.0, HIDE, -HIDE, HIDE
for name in s:
    if name.startswith("q"):
        s[name][WRIST] = -HIDE if int(name[1:]) < 50 else HIDE if int(name[1:]) > 50 else 0.0
stats_path.write_text(json.dumps(stats, indent=4))
print(f"{args.output}: {len(a)} frames, lead {args.k} frames, wrist held at {args.wrist} deg, task '{TASK}'")
