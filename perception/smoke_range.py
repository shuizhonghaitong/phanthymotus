"""Timed JPEG-to-distance inference including the dense ROS payload encoder."""
import time
import cv2
import numpy as np
from plugins.range_net import RangeNet, encode

net = RangeNet()
rng = np.random.default_rng(117)
frames = []
for i in range(6):
    rgb = cv2.resize(rng.integers(0, 256, (135, 240, 3), dtype=np.uint8), (1920, 1080))
    cv2.rectangle(rgb, (600+i*80, 400), (1200+i*60, 1000), (45, 90, 170), -1)
    frames.append(cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
del rgb
for frame in frames:
    net.infer(frame)
print("DARVIN_SMOKE_READY=%d" % time.time_ns(), flush=True)
print("DARVIN_SMOKE_WORK_START=%d" % time.time_ns(), flush=True)
start = time.monotonic()
count = 0
while time.monotonic() - start < 8:
    result, depth = net.infer(frames[count % len(frames)])
    assert 0 < result["pred_distance"] < 15 and np.isfinite(depth).all() and encode(depth)
    count += 1
elapsed = time.monotonic() - start
print("DARVIN_SMOKE_WORK_END=%d" % time.time_ns(), flush=True)
print("DARVIN_SMOKE_FPS=%.5f" % (count / elapsed), flush=True)
