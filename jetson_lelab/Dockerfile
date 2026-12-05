FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg build-essential linux-libc-dev cmake pkg-config libusb-1.0-0 libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*
# CPU build of torch keeps the image small enough to send through the Wendy tunnel.
# Pin the versions LeRobot 0.6.0 accepts (torch<2.12): an unpinned CPU torch is too
# new, and pip then swaps in PyPI's CUDA build (+3.4 GB of nvidia/triton libraries).
RUN pip install --no-cache-dir "torch==2.11.0+cpu" "torchvision==0.26.0+cpu" --index-url https://download.pytorch.org/whl/cpu \
 && pip freeze | grep -E "^torch(vision)?==" > /tmp/torch-constraints.txt
RUN pip install --no-cache-dir -c /tmp/torch-constraints.txt "lerobot[core_scripts,fastwam,feetech,training,smolvla] @ git+https://github.com/huggingface/lerobot.git@v0.6.0" \
    "fastapi[standard]>=0.115.12" "websockets>=15.0.1" "uvicorn>=0.24.0" "psutil>=5.9.0" "pymycobot==3.9.7" "depthai==2.34.0.0"
# pymycobot runs lsb_release and, on "Debian", imports linuxcnc (for a different robot).
RUN printf '#!/bin/sh\necho "Distributor ID: Container"\n' > /usr/local/bin/lsb_release && chmod +x /usr/local/bin/lsb_release
WORKDIR /app
COPY src/ .
RUN pip install --no-cache-dir --no-deps -e ./mecharm
COPY start.sh .
# Recordings, calibration and robot settings survive redeploys.
ENV HOME=/data/home HF_HOME=/data/huggingface PYTHONUNBUFFERED=1
CMD ["sh", "/app/start.sh"]

# Checkpoints arrive as ~200 MB tar pieces, one layer each, so no single transfer through
# the Wendy tunnel runs long. start.sh joins them into /data/models on first start:
# /data/models/smolvla_aug_20k (best) and /data/models/act_c50aug_15k (fast).
COPY model_parts/SHA256SUMS /app/model_parts/
COPY model_parts/act_c50aug_15k.tar.part-aa /app/model_parts/
COPY model_parts/smolvla_aug_20k.tar.part-aa /app/model_parts/
COPY model_parts/smolvla_aug_20k.tar.part-ab /app/model_parts/
COPY model_parts/smolvla_aug_20k.tar.part-ac /app/model_parts/
COPY model_parts/smolvla_aug_20k.tar.part-ad /app/model_parts/
COPY model_parts/smolvla_aug_20k.tar.part-ae /app/model_parts/
