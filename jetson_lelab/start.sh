#!/bin/sh
mkdir -p "$HOME"
# Checkpoints come in the image as ~200 MB tar pieces (see Dockerfile). Join and unpack
# each one into the persistent volume once: /data/models/<name>/config.json.
if [ -f /app/model_parts/SHA256SUMS ]; then
  mkdir -p /data/models
  for name in $(ls /app/model_parts | sed -n 's/\.tar\.part-.*//p' | sort -u); do
    if [ ! -f "/data/models/$name/config.json" ]; then
      echo "[models] unpacking $name"
      if ( cd /app/model_parts && grep " $name.tar.part-" SHA256SUMS | sha256sum -c --quiet ); then
        cat /app/model_parts/"$name".tar.part-* | tar -x -C /data/models && echo "[models] $name ready"
      else
        echo "[models] $name pieces failed checksum; not unpacked"
      fi
    fi
  done
  ls /data/models
fi
# An OAK-D Lite (USB vendor 03e7) is not a webcam: turn it into one so LeLab can
# list it. Ordinary UVC webcams (e.g. a Logitech C920) appear as /dev/video* as-is.
if grep -qs 03e7 /sys/bus/usb/devices/*/idVendor; then
  echo "[cameras] OAK-D found; starting the UVC bridge"
  ( while true; do python scripts/oakd_uvc_bridge.py --resolution 480p; sleep 5; done ) &
  sleep 12
else
  echo "[cameras] no OAK-D found; using plain webcams only"
fi
ls -l /dev/video* /dev/ttyACM* 2>/dev/null
for f in /sys/class/video4linux/video*/name; do echo "$f: $(cat "$f")"; done
exec python launch.py --no-open
