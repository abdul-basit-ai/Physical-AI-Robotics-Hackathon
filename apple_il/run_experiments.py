#!/usr/bin/env python3
"""Train and score policy variants on HF Jobs, all on the station's LeRobot v0.6.0.

    python run_experiments.py                 # submit every run in RUNS
    python run_experiments.py act_fix8 ...    # submit only these

Each job trains, saves a checkpoint every 5000 steps (pushed to the model repo),
replays the held-out D episodes through every checkpoint with eval_replay.py and
uploads the scores to <model repo>/eval/results.jsonl.

Continue training when new data comes (no training from scratch):
    "CONTINUE <source model repo> <step|best> <extra steps>" as a run's flags resumes the source
    checkpoint's weights AND optimizer, scheduler, RNG and step on a new dataset. LeRobot v0.6.0
    rebuilds the normalisation stats from the new dataset on resume. "best" picks the source
    checkpoint with the lowest held-out mode-10 error in its eval/results.jsonl. Results go to a
    new repo (never the source), with DATA_RECIPE.json naming the source checkpoint and data.
    New data: add recordings to v4_recipe.json, rebuild with build_v4.py, push, then add a
    CONTINUE run whose source is the last continued model.
"""
import json
import base64
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token

COMMIT = "30da8e687a6dfc617fcd94afc367ac7071c376ce"  # lerobot v0.6.0, as installed at the station
NS = "hack202612"  # team org: models, datasets and the experiments repo live here (jobs bill to the submitting account)
FLAVOR = "a10g-large"  # GPU for any run not listed in FLAVORS
FLAVORS = {n: "a100-large" for n in ("smolvla_fix8", "act_fix8_aug", "diffusion_fix8")}
FLAVORS.update({"act_fix15": "h200", "act_fix8_reg": "rtx-pro-6000"})
FLAVORS.update({"act_fix8_c30": "a100-large", "act_fix8_c20": "rtx-pro-6000", "act_fix8_c50_aug": "h200"})
FLAVORS.update({"smolvla_fix8_aug": "h200", "smolvla_fix8_40k": "a100-large"})
# Round 3 (night of 3 Dec): all 21 demos, seeds, SmolVLA chunk 30 / full fine-tune, ACT c20+aug, fine-tune test.
FLAVORS.update({"smolvla_abcd_aug": "h200", "smolvla_fix8_aug_s2": "h200", "smolvla_fix8_aug_s3": "a100-large",
                "smolvla_fix8_aug_c30": "h200", "smolvla_fix8_aug_full": "h200", "act_fix8_c20_aug": "rtx-pro-6000",
                "smolvla_ft_test": "a100-large"})
FLAVORS.update({"smolvla_v10img_aug": "h200"})  # same GPU as smolvla_fix8_aug
FLAVORS.update({"act_fix8_bs32_r": "a100-large", "act_fix8_c30_r": "rtx-pro-6000", "act_fix8_c20_r": "rtx-pro-6000",
                "act_fix8_c50_aug_r": "h200", "diffusion_fix8_r": "a100-large"})
# 4 Dec, V4: the three best V3 configs retrained on V4 train (L/L1/M/M1/N held out), one H200 each.
FLAVORS.update({"smolvla_v4_aug": "h200", "act_v4_c50_aug": "h200", "diffusion_v4": "h200"})
# V3 models scored on V4 val (no training), short jobs.
FLAVORS.update({n: "a100-large" for n in ("v3eval_smolvla_fix8_aug", "v3eval_smolvla_v10img_aug",
                                          "v3eval_act_fix8_c50_aug", "v3eval_diffusion_fix8")})
# Phase B: continue the best V4 checkpoints on all of V4 (val included). Dry run first.
FLAVORS.update({"continue_test": "a100-large", "smolvla_v4all": "h200", "act_v4all": "h200", "diffusion_v4all": "h200"})
TIMEOUT = "4h"
EXP_REPO = f"{NS}/apple-picking-v3-experiments"  # logs, scores, plots and README for every run
ACT = "--policy.type=act --steps=20000 --batch_size=8"
SMOL_AUG = "--policy.path=/tmp/smolbase --steps=20000 --batch_size=32 --dataset.image_transforms.enable=true"

RUNS = {
    # name: (train dataset, test dataset, train flags, modes for every checkpoint, extra modes for the last)
    "act_fix8": ("apple_v3_abc_fix8", "apple_v3_d_fix8", ACT, "10", "20 te full"),
    "act_fix8_aug": ("apple_v3_abc_fix8", "apple_v3_d_fix8", ACT + " --dataset.image_transforms.enable=true", "10", "20 te full"),
    "act_fix8_c50": ("apple_v3_abc_fix8", "apple_v3_d_fix8", ACT + " --policy.chunk_size=50 --policy.n_action_steps=50", "10", "20 te full"),
    "act_fix8_bs32": ("apple_v3_abc_fix8", "apple_v3_d_fix8", "--policy.type=act --steps=20000 --batch_size=32", "10", "20 te full"),
    # Smaller, more regularised ACT with augmentation, against the train-vs-D gap seen in act_fix8.
    "act_fix8_reg": ("apple_v3_abc_fix8", "apple_v3_d_fix8",
                     ACT + " --policy.dim_model=256 --policy.dim_feedforward=1024 --policy.dropout=0.3"
                     " --dataset.image_transforms.enable=true", "10", "20 te full"),
    # Round 2: shorter chunks won in round 1 (c50 beat c100, both best re-planning every 10 frames).
    "act_fix8_c30": ("apple_v3_abc_fix8", "apple_v3_d_fix8", ACT + " --policy.chunk_size=30 --policy.n_action_steps=30", "10", "20 te full"),
    "act_fix8_c20": ("apple_v3_abc_fix8", "apple_v3_d_fix8", ACT + " --policy.chunk_size=20 --policy.n_action_steps=20", "10", "5 te full"),
    "act_fix8_c50_aug": ("apple_v3_abc_fix8", "apple_v3_d_fix8",
                         ACT + " --policy.chunk_size=50 --policy.n_action_steps=50 --dataset.image_transforms.enable=true",
                         "10", "20 te full"),
    # SmolVLA led round 1 and was still improving at 20k.
    "smolvla_fix8_aug": ("apple_v3_abc_fix8", "apple_v3_d_fix8",
                         "--policy.path=/tmp/smolbase --steps=20000 --batch_size=32 --dataset.image_transforms.enable=true",
                         "10", "full"),
    # Resume smolvla_fix8 from its 20k checkpoint (optimizer + scheduler state) to 40k.
    "smolvla_fix8_40k": ("apple_v3_abc_fix8", "apple_v3_d_fix8", "RESUME smolvla_fix8_apple_v3 020000 40000", "10", "full"),
    # Runs stopped by the personal storage limit, resumed from their last saved checkpoint.
    "act_fix8_bs32_r": ("apple_v3_abc_fix8", "apple_v3_d_fix8", "RESUME act_fix8_bs32_apple_v3 015000 20000", "10", "20 te full"),
    "act_fix8_c30_r": ("apple_v3_abc_fix8", "apple_v3_d_fix8", "RESUME act_fix8_c30_apple_v3 010000 20000", "10", "20 te full"),
    "act_fix8_c20_r": ("apple_v3_abc_fix8", "apple_v3_d_fix8", "RESUME act_fix8_c20_apple_v3 015000 20000", "10", "5 te full"),
    "act_fix8_c50_aug_r": ("apple_v3_abc_fix8", "apple_v3_d_fix8", "RESUME act_fix8_c50_aug_apple_v3 015000 20000", "10", "20 te full"),
    "diffusion_fix8_r": ("apple_v3_abc_fix8", "apple_v3_d_fix8", "RESUME diffusion_fix8_apple_v3 020000 30000", "10", "default"),
    "act_fix15": ("apple_v3_abc_fix15", "apple_v3_d_fix15", ACT, "10", "20 te full"),
    "smolvla_fix8": ("apple_v3_abc_fix8", "apple_v3_d_fix8",
                     "--policy.path=/tmp/smolbase --steps=20000 --batch_size=32", "10", "full"),
    "diffusion_fix8": ("apple_v3_abc_fix8", "apple_v3_d_fix8",
                       "--policy.type=diffusion --steps=30000 --batch_size=32 --policy.resize_shape=[240,320] "
                       "--policy.crop_ratio=0.95", "10", "default"),
    # Round 3. Org private storage is capped at 100 GB, so these keep a checkpoint (weights + optimizer state)
    # every 10k steps instead of 5k; the full fine-tune keeps only its final checkpoint (its optimizer state is ~4x).
    "smolvla_abcd_aug": ("apple_v3_abcd_fix8", "apple_v3_d_fix8", SMOL_AUG + " --save_freq=10000", "10", "full"),  # D is in training here
    "smolvla_fix8_aug_s2": ("apple_v3_abc_fix8", "apple_v3_d_fix8", SMOL_AUG + " --seed=1001 --save_freq=10000", "10", "full"),
    "smolvla_fix8_aug_s3": ("apple_v3_abc_fix8", "apple_v3_d_fix8", SMOL_AUG + " --seed=1002 --save_freq=10000", "10", "full"),
    "smolvla_fix8_aug_c30": ("apple_v3_abc_fix8", "apple_v3_d_fix8",
                             SMOL_AUG + " --policy.chunk_size=30 --policy.n_action_steps=30 --save_freq=10000", "10", "full"),
    "smolvla_fix8_aug_full": ("apple_v3_abc_fix8", "apple_v3_d_fix8",
                              SMOL_AUG + " --policy.freeze_vision_encoder=false --policy.train_expert_only=false --save_freq=20000",
                              "10", "full"),
    "act_fix8_c20_aug": ("apple_v3_abc_fix8", "apple_v3_d_fix8",
                         ACT + " --policy.chunk_size=20 --policy.n_action_steps=20 --dataset.image_transforms.enable=true"
                         " --save_freq=10000", "10", "5 te full"),
    # Fine-tune test: the best V3 model (smolvla_fix8_aug @ 20k) on another dataset with new stats.
    "smolvla_ft_test": ("apple_v3_abcd_fix8", "apple_v3_d_fix8", "FINETUNE smolvla_fix8_aug_apple_v3 020000 1000", "10", "full"),
    # V10: the best config (smolvla_fix8_aug, identical flags) on V3 abc + V1/V2, whose wrong joint calibration
    # was corrected from the camera images. Same held-out D, so scores compare directly.
    "smolvla_v10img_aug": ("apple_v10img_abc_fix8", "apple_v3_d_fix8",
                           "--policy.path=/tmp/smolbase --steps=20000 --batch_size=32 --dataset.image_transforms.enable=true",
                           "10", "full"),
    # 4 Dec, V4. Train on V4 a..k (19 recordings, 57 eps), test on held-out V4 l,l1,m,m1,n (15 eps).
    # Same flags as the V3 winners, so V3 vs V4 compares data, not settings. Checkpoints (weights + optimizer
    # state) every 10k steps to stay under the 100 GB org storage cap.
    "smolvla_v4_aug": ("apple_v4_train_fix8", "apple_v4_val_fix8", SMOL_AUG + " --save_freq=10000", "10", "full"),
    "act_v4_c50_aug": ("apple_v4_train_fix8", "apple_v4_val_fix8",
                       ACT + " --policy.chunk_size=50 --policy.n_action_steps=50 --dataset.image_transforms.enable=true"
                       " --save_freq=10000", "10", "20 te full"),
    "diffusion_v4": ("apple_v4_train_fix8", "apple_v4_val_fix8",
                     "--policy.type=diffusion --steps=30000 --batch_size=32 --policy.resize_shape=[240,320] "
                     "--policy.crop_ratio=0.95 --save_freq=10000", "10", "default"),
    # Benchmark: the V3 models, unchanged, scored on the same V4 val episodes (every saved checkpoint).
    "v3eval_smolvla_fix8_aug": ("apple_v3_abc_fix8", "apple_v4_val_fix8", "EVAL smolvla_fix8_aug_apple_v3", "10", "full"),
    "v3eval_smolvla_v10img_aug": ("apple_v10img_abc_fix8", "apple_v4_val_fix8", "EVAL smolvla_v10img_aug_apple_v3", "10", "full"),
    "v3eval_act_fix8_c50_aug": ("apple_v3_abc_fix8", "apple_v4_val_fix8", "EVAL act_fix8_c50_aug_apple_v3", "10", "20 te full"),
    "v3eval_diffusion_fix8": ("apple_v3_abc_fix8", "apple_v4_val_fix8", "EVAL diffusion_fix8_apple_v3", "10", "default"),
    # Phase B: continue from each V4 run's best checkpoint on all 72 V4 episodes (L/L1/M/M1/N now in
    # training), +10k steps with the optimizer state carried over. V4 val is no longer held out for
    # these, so V3-D (the -v3d rows) is their only truly unseen test.
    "smolvla_v4all": ("apple_v4_all_fix8", "apple_v4_val_fix8", "CONTINUE smolvla_v4_aug_apple_v4 best 10000", "10", "full"),
    "act_v4all": ("apple_v4_all_fix8", "apple_v4_val_fix8", "CONTINUE act_v4_c50_aug_apple_v4 best 10000", "10", "20 te full"),
    "diffusion_v4all": ("apple_v4_all_fix8", "apple_v4_val_fix8", "CONTINUE diffusion_v4_apple_v4 best 10000", "10", "default"),
    # Dry run of CONTINUE: the best V3 SmolVLA, 200 more steps on all of V4.
    "continue_test": ("apple_v4_all_fix8", "apple_v4_val_fix8", "CONTINUE smolvla_fix8_aug_apple_v3 020000 200", "10", "full"),
    # Score the first model (shift 8 only, wrist not fixed) the same way, without retraining.
    "baseline_eval": ("apple_v3_abc_shift8", "apple_v3_d_shift8", None, "10", "20 te full"),
}

SMOL_BASE = """
python - <<'P'
import json
from huggingface_hub import snapshot_download
d = snapshot_download("lerobot/smolvla_base", local_dir="/tmp/smolbase")
c = json.load(open(d + "/config.json"))
c["input_features"] = {"observation.state": {"type": "STATE", "shape": [7]},
                       "observation.images.Main_Camera": {"type": "VISUAL", "shape": [3, 480, 640]}}
json.dump(c, open(d + "/config.json", "w"), indent=2)
P
"""

BASELINE_CKPTS = """
python - <<'P'
from huggingface_hub import snapshot_download
snapshot_download("hack202612/act_apple_v3_abc_shift8", local_dir="/tmp/run",
                  allow_patterns=[f"checkpoints/{s:06d}/pretrained_model/*" for s in (5000, 10000, 15000, 20000)])
P
"""


def script(name, train, test, flags, modes, extra, model):
    run = name.removesuffix("_r")  # a resumed run reports under its original name
    tool = base64.b64encode(Path(__file__).with_name("eval_replay.py").read_bytes()).decode()
    prep = SMOL_BASE if name.startswith("smolvla") else ""
    v4 = "v4" in train or "v4" in test
    exp_repo = f"{NS}/apple-picking-v4-experiments" if v4 else EXP_REPO
    # Eval-only jobs write next to (never over) the V3 model's own V3 scores.
    result_path = "eval/results_v4val.jsonl" if flags and flags.startswith("EVAL") else "eval/results.jsonl"
    if flags is None:
        training = BASELINE_CKPTS
    elif flags.startswith("EVAL"):
        _, source = flags.split()
        training = f"""
python -c "from huggingface_hub import snapshot_download; snapshot_download('{NS}/{source}', local_dir='/tmp/run', allow_patterns=['checkpoints/*/pretrained_model/*'])"
"""
    elif flags.startswith("RESUME"):
        _, source, step, total = flags.split()
        training = f"""{SMOL_BASE if name.startswith("smolvla") else ""}
python -c "from huggingface_hub import snapshot_download; snapshot_download('{NS}/{source}', local_dir='/tmp/run', allow_patterns=['checkpoints/*/pretrained_model/*', 'checkpoints/{step}/training_state/*'])"
rm -rf /tmp/run/.cache; ln -sfn {step} /tmp/run/checkpoints/last
lerobot-train --config_path=/tmp/run/checkpoints/{step}/pretrained_model/train_config.json --resume=true --dataset.repo_id={NS}/{train} \\
  --steps={total} --policy.repo_id={model} --policy.push_to_hub=true --policy.private=true --save_checkpoint_to_hub=true \\
  2>&1 | tee /tmp/train_log.txt
[ "${{PIPESTATUS[0]}}" -eq 0 ] || exit 1
"""
    elif flags.startswith("CONTINUE"):
        _, source, step, total = flags.split()  # main() has resolved "best" and made total absolute
        training = f"""{SMOL_BASE if "smolvla" in source else ""}
python -c "from huggingface_hub import snapshot_download; snapshot_download('{NS}/{source}', local_dir='/tmp/run', allow_patterns=['checkpoints/{step}/pretrained_model/*', 'checkpoints/{step}/training_state/*'])"
test -f /tmp/run/checkpoints/{step}/training_state/optimizer_state.safetensors || {{ echo "no optimizer state in {source} {step}"; exit 1; }}
rm -rf /tmp/run/.cache; ln -sfn {step} /tmp/run/checkpoints/last
lerobot-train --config_path=/tmp/run/checkpoints/{step}/pretrained_model/train_config.json --resume=true --dataset.repo_id={NS}/{train} \\
  --steps={total} --policy.repo_id={model} --policy.push_to_hub=true --policy.private=true --save_checkpoint_to_hub=true \\
  2>&1 | tee /tmp/train_log.txt
[ "${{PIPESTATUS[0]}}" -eq 0 ] || exit 1
rm -rf /tmp/run/checkpoints/{step}  # the source checkpoint: score only the new ones
python - <<'R'
import json
from huggingface_hub import HfApi, hf_hub_download
recipe = json.load(open(hf_hub_download('{NS}/{train}', 'meta/data_recipe.json', repo_type='dataset')))
note = {{"continued_from": "{NS}/{source}", "source_step": {int(step)}, "total_steps": {total},
        "dataset": "{NS}/{train}", "data_recipe": recipe,
        "continue_with": "run_experiments.py: CONTINUE {model.split('/')[-1]} <step> <extra steps> on the next dataset"}}
json.dump(note, open('/tmp/DATA_RECIPE.json', 'w'), indent=2)
HfApi().upload_file(path_or_fileobj='/tmp/DATA_RECIPE.json', path_in_repo='DATA_RECIPE.json', repo_id='{model}')
R
"""
    elif flags.startswith("FINETUNE"):
        _, source, step, total = flags.split()
        training = f"""
python -c "from huggingface_hub import snapshot_download; snapshot_download('{NS}/{source}', local_dir='/tmp/src', allow_patterns=['checkpoints/{step}/pretrained_model/*'])"
mv /tmp/src/checkpoints/{step}/pretrained_model /tmp/init
lerobot-train --policy.path=/tmp/init --dataset.repo_id={NS}/{train} --steps={total} --batch_size=32 \\
  --dataset.image_transforms.enable=true --policy.device=cuda --policy.repo_id={model} --policy.push_to_hub=true \\
  --policy.private=true --save_checkpoint_to_hub=true --num_workers=6 --save_freq={total} --log_freq=100 \\
  --wandb.enable=false --output_dir=/tmp/run 2>&1 | tee /tmp/train_log.txt
[ "${{PIPESTATUS[0]}}" -eq 0 ] || exit 1
"""
    else:
        save = "" if "--save_freq" in flags else "--save_freq=5000"
        training = f"""{prep}
lerobot-train --dataset.repo_id={NS}/{train} {flags} --policy.device=cuda \\
  --policy.repo_id={model} --policy.push_to_hub=true --policy.private=true --save_checkpoint_to_hub=true \\
  --num_workers=6 {save} --log_freq=200 --wandb.enable=false --output_dir=/tmp/run 2>&1 | tee /tmp/train_log.txt
[ "${{PIPESTATUS[0]}}" -eq 0 ] || exit 1
"""
    return f"""
set -uo pipefail
apt-get update -qq && apt-get install -y -qq git ffmpeg libgl1 libglib2.0-0 build-essential >/dev/null
uv venv -q /venv && . /venv/bin/activate
UV_TORCH_BACKEND=cu128 GIT_LFS_SKIP_SMUDGE=1 uv pip install -q torch==2.11.0 torchvision torchcodec \\
  "lerobot[training,smolvla,diffusion] @ git+https://github.com/huggingface/lerobot.git@{COMMIT}" || exit 1
echo {tool} | base64 -d > /tmp/eval_replay.py
{training}
CK=$(ls -d /tmp/run/checkpoints/[0-9]*/pretrained_model | sort)
LAST=$(echo "$CK" | tail -1)
cd /tmp
python eval_replay.py --label {name} --model $CK --data {NS}/{test} --modes {modes} --out res.jsonl
python eval_replay.py --label {name} --model $LAST --data {NS}/{test} --modes {extra} --out res.jsonl
python eval_replay.py --label {name}-train --model $LAST --data {NS}/{train} --modes 10 --episodes 0 7 14 --out res.jsonl
{f"python eval_replay.py --label {name}-v3d --model $CK --data {NS}/apple_v3_d_fix8 --modes 10 --out res.jsonl" if v4 and not flags.startswith("EVAL") else ""}
python -c "from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='res.jsonl', path_in_repo='{result_path}', repo_id='{model}')"
# Scores and the full training log also go to the experiments repo, under runs/<name>/.
# Checkpoints (weights + optimizer state) stay in the run's own repo, so storage is not doubled.
mkdir -p /tmp/exp/eval /tmp/exp/logs && cp res.jsonl /tmp/exp/eval/results.jsonl && cp /tmp/train_log.txt /tmp/exp/logs/ 2>/dev/null
python -c "from huggingface_hub import HfApi; a=HfApi(); a.create_repo('{exp_repo}', private=True, exist_ok=True); a.upload_folder(repo_id='{exp_repo}', folder_path='/tmp/exp', path_in_repo='runs/{run}', commit_message='Add results of {run}')"
echo ALL_DONE
"""


def best_step(api, source):
    """Checkpoint of `source` with the lowest held-out mode-10 error (its own label, not -train/-v3d)."""
    path = api.hf_hub_download(f"{NS}/{source}", "eval/results.jsonl")
    rows = [json.loads(line) for line in open(path) if line.strip()]
    rows = [r for r in rows if str(r["mode"]) == "10" and not r["label"].endswith(("-train", "-v3d"))]
    if not rows:
        raise SystemExit(f"{source}: no held-out scores yet (job still running?)")
    best = min(rows, key=lambda r: r["err"])
    step = best["model"].split("checkpoints/")[1].split("/")[0]  # rows carry the checkpoint path
    print(f"  {source}: best checkpoint {step} (err {best["err"]:.2f} deg on {best["data"]})", file=sys.stderr)
    return step


def resolve_continue(api, flags):
    _, source, step, extra = flags.split()
    step = best_step(api, source) if step == "best" else step
    return f"CONTINUE {source} {step} {int(step) + int(extra)}"


def main():
    api = HfApi()
    for name in sys.argv[1:] or RUNS:
        train, test, flags, modes, extra = RUNS[name]
        if flags and flags.startswith("CONTINUE"):
            flags = resolve_continue(api, flags)
        if flags is None:
            model = f"{NS}/act_apple_v3_abc_shift8"
        elif flags.startswith("EVAL"):
            model = f"{NS}/{flags.split()[1]}"  # existing V3 model; scores go to eval/results_v4val.jsonl
        elif "v4" in train:
            model = f"{NS}/{name.removesuffix('_r')}_apple_v4"
        else:
            model = f"{NS}/{name.removesuffix('_r')}_apple_v3"
        if flags and flags.startswith("CONTINUE") and model == f"{NS}/{flags.split()[1]}":
            raise SystemExit(f"{name}: would write into its own source {model}")
        api.create_repo(model, private=True, exist_ok=True)
        job = api.run_job(
            image="ghcr.io/astral-sh/uv:python3.12-bookworm",
            command=["bash", "-c", script(name, train, test, flags, modes, extra, model)],
            flavor=FLAVORS.get(name, FLAVOR),
            timeout=TIMEOUT,
            secrets={"HF_TOKEN": get_token()},
            labels={"apple": name},
        )
        print(name, job.id, model)


if __name__ == "__main__":
    main()
