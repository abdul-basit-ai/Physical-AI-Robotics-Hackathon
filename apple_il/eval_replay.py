#!/usr/bin/env python3
"""Replay recorded episodes through a trained policy, frame by frame, as rollout would.

    python eval_replay.py --model DIR [DIR ...] --data REPO [REPO ...] --modes 10 te full \
        [--episodes 0 1 2] [--frames N] [--out results.jsonl] [--upload MODEL_REPO]

Each frame's recorded image and state go to policy.select_action, so chunking and
re-planning behave as on the robot. The emitted action is compared with the recorded
(lead-shifted) action. Joints 1-5 decide the score; joint 6 and the pump are reported
apart. "hold" is the error of simply staying where the arm is; skill = 1 - err/hold,
so above 0 means the policy points the arm the right way better than standing still.

Modes: an integer = n_action_steps (actions executed before re-planning), "full" =
the trained chunk size, "te" = ACT temporal ensembling (re-plan every frame), "default"
= the config as saved.
"""
import argparse
import json
import time

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

PUMP_ON, PUMP_OFF = 0.6, 0.4  # rollout thresholds (mecharm270.py)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(path, mode):
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device()
    if mode == "te":
        cfg.n_action_steps, cfg.temporal_ensemble_coeff = 1, 0.01
    elif mode == "full":
        cfg.n_action_steps = getattr(cfg, "chunk_size", getattr(cfg, "horizon", cfg.n_action_steps))
    elif mode != "default":
        cfg.n_action_steps = int(mode)
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(cfg.device).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": cfg.device}}
    )
    return policy, pre, post


def pump_states(level):
    out, on = [], False
    for v in level:
        on = True if v >= PUMP_ON else False if v <= PUMP_OFF else on
        out.append(on)
    return np.array(out)


def switches(on):
    d = np.diff(on.astype(int))
    return [(i + 1, +1) for i in np.flatnonzero(d == 1)] + [(i + 1, -1) for i in np.flatnonzero(d == -1)]


def replay(policy, pre, post, data, episodes, frames):
    cols = data.hf_dataset.with_format(None)
    ep = np.array(cols["episode_index"])
    actions = np.array(cols["action"], dtype=np.float32)
    states = np.array(cols["observation.state"], dtype=np.float32)
    preds = np.full_like(actions, np.nan)
    seconds = []
    for e in episodes:
        policy.reset()
        for i in np.flatnonzero(ep == e)[:frames]:
            item = data[int(i)]
            obs = {k: v for k, v in item.items() if k.startswith("observation.")}
            obs["task"] = item["task"]
            t0 = time.perf_counter()
            with torch.inference_mode():
                a = post(policy.select_action(pre(obs)))
            seconds.append(time.perf_counter() - t0)
            preds[i] = a.squeeze(0).float().cpu().numpy()
    return preds, actions, states, ep, np.array(seconds)


def score(preds, actions, states, ep, fps):
    used = ~np.isnan(preds[:, 0])
    P, A, S, E = preds[used], actions[used], states[used], ep[used]
    err = np.abs(P[:, :5] - A[:, :5])
    hold = np.abs(S[:, :5] - A[:, :5])
    moving = hold.max(1) > 1.0
    timing, missed, extra = [], 0, 0
    for e in np.unique(E):
        true = switches(A[E == e, 6] > 0.5)
        got = switches(pump_states(P[E == e, 6]))
        left = list(got)
        for t, sign in true:
            near = [g for g in left if g[1] == sign and abs(g[0] - t) <= 3 * fps]
            if not near:
                missed += 1
                continue
            best = min(near, key=lambda g: abs(g[0] - t))
            left.remove(best)
            timing.append((best[0] - t) / fps)
        extra += len(left)
    return {
        "frames": int(used.sum()),
        "err": float(err.mean()),
        "hold": float(hold.mean()),
        "skill": float(1 - err.mean() / hold.mean()),
        "err_moving": float(err[moving].mean()),
        "hold_moving": float(hold[moving].mean()),
        "skill_moving": float(1 - err[moving].mean() / hold[moving].mean()),
        "per_joint": err.mean(0).round(2).tolist(),
        "wrist_err": float(np.abs(P[:, 5] - A[:, 5]).mean()),
        "pump_frame_acc": float((pump_states(P[:, 6]) == (A[:, 6] > 0.5)).mean()),
        "pump_switches": len(timing) + missed,
        "pump_missed": missed,
        "pump_extra": extra,
        "pump_timing_s": float(np.mean(np.abs(timing))) if timing else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["default"])
    ap.add_argument("--episodes", nargs="*", type=int)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="results.jsonl")
    args = ap.parse_args()
    for path in args.model:
        for mode in args.modes:
            policy, pre, post = load(path, mode)
            for repo in args.data:
                data = LeRobotDataset(repo)
                episodes = args.episodes if args.episodes is not None else range(data.meta.total_episodes)
                *arrays, sec = replay(policy, pre, post, data, episodes, args.frames)
                res = score(*arrays, data.fps)
                res["infer_ms_p50"] = float(np.median(sec) * 1000)
                res["infer_ms_p99"] = float(np.percentile(sec, 99) * 1000)
                row = {"label": args.label, "model": path, "mode": mode, "data": repo, **res}
                print(json.dumps(row), flush=True)
                with open(args.out, "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
