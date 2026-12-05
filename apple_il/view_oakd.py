#!/usr/bin/env python3
"""Show the OAK-D Lite colour feed in a window (camera plugged into this computer).

    ../IMECHackathon2026/.venv/bin/python view_oakd.py        # press q to close
"""

import cv2
import depthai as dai

pipeline = dai.Pipeline()
camera = pipeline.createColorCamera()
camera.setPreviewSize(640, 480)  # the size the recordings use
camera.setInterleaved(False)
camera.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
camera.setFps(30)
out = pipeline.createXLinkOut()
out.setStreamName("rgb")
camera.preview.link(out.input)

if not dai.Device.getAllAvailableDevices():
    raise SystemExit("No OAK-D found. Plug it into this computer (a USB 3 data cable) and retry.")

with dai.Device(pipeline) as device:
    queue = device.getOutputQueue("rgb", maxSize=1, blocking=False)
    while True:
        cv2.imshow("OAK-D Lite", queue.get().getCvFrame())
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cv2.destroyAllWindows()
