import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

MAX_LAG = 15
BOOKKEEPING = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect a LeRobot-format demonstration dataset and write a markdown report with plots."
    )
    parser.add_argument(
        "source", help="Hugging Face dataset repo id or local dataset folder"
    )
    parser.add_argument("--out", required=True, help="Folder for report.md and plots")
    parser.add_argument(
        "--cache", default="/home/ec2-user/SageMaker/datasets", help="Download folder"
    )
    parser.add_argument(
        "--plot-episodes", type=int, default=3, help="Number of episodes to plot"
    )
    return parser.parse_args()


def resolve_root(source, cache):
    local = Path(source)
    if local.exists():
        return local
    target = Path(cache) / source.replace("/", "__")
    snapshot_download(repo_id=source, repo_type="dataset", local_dir=target)
    return target


def load_frames(root):
    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        raise SystemExit(f"No parquet files under {root / 'data'}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def load_tasks(root):
    parquet = root / "meta" / "tasks.parquet"
    jsonl = root / "meta" / "tasks.jsonl"
    if parquet.exists():
        table = pd.read_parquet(parquet)
        if "task" not in table.columns:
            table = table.reset_index().rename(columns={"index": "task"})
        return table
    if jsonl.exists():
        return pd.read_json(jsonl, lines=True)
    return pd.DataFrame()


def dim_names(feature, size):
    names = feature.get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    if isinstance(names, list) and len(names) == size:
        return [str(n) for n in names]
    return [f"dim_{i}" for i in range(size)]


def stack(frames, column):
    values = np.stack([np.ravel(v) for v in frames[column]]).astype(np.float64)
    return values.reshape(len(frames), -1)


def best_lag(action, state, episodes):
    scores = []
    for lag in range(MAX_LAG + 1):
        errors = []
        for ep in np.unique(episodes):
            idx = np.where(episodes == ep)[0]
            if len(idx) <= lag:
                continue
            errors.append(np.abs(action[idx[: len(idx) - lag]] - state[idx[lag:]]))
        scores.append(np.concatenate(errors).mean(axis=0))
    scores = np.stack(scores)
    return scores.argmin(axis=0), scores.min(axis=0), scores[0]


def md_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def plot_episode(frames, ep, action, state, names, fps, path):
    idx = np.where(frames["episode_index"].to_numpy() == ep)[0]
    t = np.arange(len(idx)) / fps
    cols = 2
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(12, 2.4 * rows), sharex=True, squeeze=False
    )
    for i, name in enumerate(names):
        ax = axes[i // cols][i % cols]
        ax.plot(
            t, state[idx, i], label="observation.state", color="#2b6cb0", linewidth=1.6
        )
        ax.plot(
            t,
            action[idx, i],
            label="action",
            color="#dd6b20",
            linewidth=1.2,
            linestyle="--",
        )
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(len(names), rows * cols):
        axes[j // cols][j % cols].axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("seconds")
    axes[0][0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(f"Episode {ep}: action vs state", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_lengths(lengths, fps, path):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(
        lengths / fps,
        bins=min(30, max(5, len(lengths) // 2)),
        color="#2b6cb0",
        alpha=0.85,
    )
    ax.set_xlabel("episode length (seconds)")
    ax.set_ylabel("episodes")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    args = parse_args()
    root = resolve_root(args.source, args.cache)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    info = json.loads((root / "meta" / "info.json").read_text())
    features = info.get("features", {})
    fps = info.get("fps", 30)
    frames = load_frames(root)
    tasks = load_tasks(root)
    episodes = frames["episode_index"].to_numpy()

    cameras = [k for k, v in features.items() if v.get("dtype") in ("video", "image")]
    vectors = [
        k
        for k, v in features.items()
        if v.get("dtype", "").startswith("float")
        and k in frames.columns
        and k not in BOOKKEEPING
    ]

    report = [f"# Dataset inspection: `{args.source}`", ""]
    report += ["## Overview", ""]
    report += [
        md_table(
            ["Field", "Value"],
            [
                ["Format version", info.get("codebase_version", "unknown")],
                ["Robot type", info.get("robot_type", "unknown")],
                ["Episodes", info.get("total_episodes", len(np.unique(episodes)))],
                ["Frames", len(frames)],
                ["FPS", fps],
                ["Duration", f"{len(frames) / fps / 60:.1f} min"],
                ["Cameras", ", ".join(f"`{c}`" for c in cameras) or "none"],
            ],
        ),
        "",
    ]

    report += ["## Features", ""]
    report += [
        md_table(
            ["Key", "Type", "Shape"],
            [[f"`{k}`", v.get("dtype"), v.get("shape")] for k, v in features.items()],
        ),
        "",
    ]

    if not tasks.empty:
        report += ["## Tasks", ""]
        report += [f"- {t}" for t in tasks["task"].astype(str).tolist()[:20]]
        report += [""]

    lengths = frames.groupby("episode_index").size().to_numpy()
    plot_lengths(lengths, fps, out / "episode_lengths.png")
    report += ["## Episode lengths", ""]
    report += [
        md_table(
            ["Min", "Median", "Max", "Std"],
            [
                [
                    f"{lengths.min() / fps:.1f} s",
                    f"{np.median(lengths) / fps:.1f} s",
                    f"{lengths.max() / fps:.1f} s",
                    f"{lengths.std() / fps:.1f} s",
                ]
            ],
        ),
        "",
        "![Episode lengths](episode_lengths.png)",
        "",
    ]

    issues = []
    if "timestamp" in frames.columns:
        timestamps = np.array(
            [np.ravel(v)[0] for v in frames["timestamp"]], dtype=float
        )
        gaps = []
        for ep in np.unique(episodes):
            dt = np.diff(timestamps[episodes == ep])
            if len(dt) and (dt.max() > 1.5 / fps or dt.min() <= 0):
                gaps.append(int(ep))
        if gaps:
            issues.append(
                f"Timestamp gaps or non-increasing timestamps in episodes {gaps[:20]}"
            )
    short = np.where(lengths < 0.5 * np.median(lengths))[0]
    long = np.where(lengths > 2.0 * np.median(lengths))[0]
    if len(short):
        issues.append(
            f"Unusually short episodes, possibly failed or cut: {short.tolist()[:20]}"
        )
    if len(long):
        issues.append(
            f"Unusually long episodes, possibly hesitant or retried: {long.tolist()[:20]}"
        )

    for key in vectors:
        values = stack(frames, key)
        names = dim_names(features[key], values.shape[1])
        report += [f"## `{key}` statistics", ""]
        report += [
            md_table(
                ["Dim", "Min", "Max", "Mean", "Std"],
                [
                    [
                        n,
                        f"{values[:, i].min():.3f}",
                        f"{values[:, i].max():.3f}",
                        f"{values[:, i].mean():.3f}",
                        f"{values[:, i].std():.3f}",
                    ]
                    for i, n in enumerate(names)
                ],
            ),
            "",
        ]
        flat = [n for i, n in enumerate(names) if values[:, i].std() < 1e-6]
        if flat:
            issues.append(f"`{key}` has constant dimensions: {flat}")
        if np.isnan(values).any():
            issues.append(f"`{key}` contains NaN values")

    if "action" in frames.columns and "observation.state" in frames.columns:
        action = stack(frames, "action")
        state = stack(frames, "observation.state")
        if action.shape[1] == state.shape[1]:
            names = dim_names(features["observation.state"], state.shape[1])
            lags, err, err0 = best_lag(action, state, episodes)
            report += ["## How actions relate to state", ""]
            report += [
                "For each dimension, the lag in frames at which `action[t]` best matches `observation.state[t + lag]`. "
                "A consistent small lag means actions are position targets the robot follows. "
                "A large error means the robot does not track the command, for example a gripper or suction channel.",
                "",
            ]
            report += [
                md_table(
                    [
                        "Dim",
                        "Best lag (frames)",
                        "Best lag (ms)",
                        "Error at best lag",
                        "Error at lag 0",
                    ],
                    [
                        [
                            n,
                            int(lags[i]),
                            f"{lags[i] * 1000 / fps:.0f}",
                            f"{err[i]:.3f}",
                            f"{err0[i]:.3f}",
                        ]
                        for i, n in enumerate(names)
                    ],
                ),
                "",
            ]
            report += ["## Episode plots", ""]
            for ep in np.unique(episodes)[: args.plot_episodes]:
                name = f"episode_{int(ep):03d}.png"
                plot_episode(frames, ep, action, state, names, fps, out / name)
                report += [f"![Episode {int(ep)}]({name})", ""]
        else:
            issues.append(
                f"Action has {action.shape[1]} dims but state has {state.shape[1]}; actions may be in a different space, such as end-effector or velocity"
            )

    report += ["## Possible issues", ""]
    report += (
        [f"- {i}" for i in issues]
        if issues
        else [
            "- None detected by automatic checks. Still watch a few episodes before training."
        ]
    )
    report += [""]

    (out / "report.md").write_text("\n".join(report))
    print(f"Report written to {out / 'report.md'}")


if __name__ == "__main__":
    main()
