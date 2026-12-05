# LeLab on a Jetson

Use this folder to run the hackathon’s LeLab station and policies on a Jetson with Docker and the Wendy CLI. The image pins the CPU build of PyTorch to `2.11.0+cpu` to keep LeRobot v0.6.0 from pulling in the 3.4 GB CUDA build. It ships the checkpoints in 200 MB pieces for uploads and reassembles them on the device at first start.

| File | Role |
|---|---|
| [`Dockerfile`](Dockerfile) | full image with LeLab, the MechArm adapter and the checkpoint pieces |
| [`Dockerfile.base`](Dockerfile.base), [`Dockerfile.stageA`](Dockerfile.stageA) | staged images without checkpoints, for slow or interrupted uploads |
| [`start.sh`](start.sh) | joins and checks the checkpoint pieces on first start, then starts the OAK-D bridge and LeLab |
| [`wendy.json`](wendy.json) | device entitlements for USB, the arm's serial port, the camera and a persistent `/data` volume |

## Prepare the build folder

`src/` and `model_parts/` are not in this repository. Fill them before building.

```bash
mkdir -p src model_parts
cp -r ../IMECHackathon2026/lelab ../IMECHackathon2026/mecharm ../IMECHackathon2026/launch.py src/
```

Copy them from a station bundle that already has both patches from [`../station`](../station/README.md) applied. Each checkpoint goes in as a tar of its folder, split into 200 MB pieces with a checksum file.

```bash
tar -cf - -C ../deploy smolvla_v4aug_20k | split -b 200m - model_parts/smolvla_v4aug_20k.tar.part-
(cd model_parts && shasum -a 256 *.tar.part-* > SHA256SUMS)
```

List every piece in a `COPY` line of the `Dockerfile`. On first start `start.sh` checks the pieces against `SHA256SUMS` and unpacks each checkpoint into `/data/models/<name>/`.

## Deploy

Deploy from a computer on the same local network as the Jetson, because the Wendy cloud tunnel ends long uploads after about 30 minutes.

```bash
wendy --device <device>.local run --deploy --restart-unless-stopped -y
wendy --device <device>.local device logs apple-lelab
```

If `.local` does not resolve, use the address that `wendy discover` reports. The logs show one "ready" line per checkpoint and "OAK-D found" once the camera is detected. To open LeLab from your own computer, forward its port through the tunnel.

```bash
wendy --device <device> cloud tunnel 8001:8000
```

Then open `http://localhost:8001`.

## Rollout

Choose the policy folder under `/data/models/`, set the task to "Pick the apple and place it in the box", turn off "Home before start", and start from the rest pose near `[-91, 55, -35, 29, 65, 0]`. SmolVLA runs on the Jetson CPU and needs several seconds per re-plan, while ACT re-plans fast enough for smooth motion. Keep someone at the arm's power switch during every rollout.
