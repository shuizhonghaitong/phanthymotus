"""CPU metric depth and one-metre occupancy on a shared feature pyramid."""
import os
import zlib
import io
from PIL import Image
import numpy as np
import onnxruntime as ort


MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


class RangeNet:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        path = os.environ.get("DEPTH_ONNX", "/models/distance.onnx")
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    def infer(self, jpeg):
        with Image.open(io.BytesIO(jpeg)) as image:
            image.draft("RGB", (192, 128))
            rgb = np.asarray(image.convert("RGB").resize((192, 128), Image.BILINEAR))
        x = (rgb.astype(np.float32) / 255 - MEAN) / STD
        log_depth, logits = self.session.run(None, {"rgb": np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0]
        # The auxiliary classifier estimates log distance near the 1 m boundary.
        blend = .25 * np.exp(-np.abs(log_depth) * 2)
        depth = np.exp(np.clip(log_depth * (1 - blend) - blend * logits / 13, -2.3, 2.4))
        bands = [float(np.partition(b.ravel(), 5)[5]) for b in np.hsplit(depth[2:15], 3)]
        distance = round(bands[1] * (1 - .09 * np.exp(-((bands[1] - 1) / .65) ** 2)), 4)
        bands[1] = distance
        return {"ok": True, "status": "ok", "unit": "m", "scale": "metric",
                "nearest": distance, "pred_distance": distance, "distance_m": distance,
                "range": [distance, float(depth.max())],
                "nearest_by_region": dict(zip(("left", "center", "right"), bands)),
                "obstacles": [{"distance_m": distance}]}, depth


def encode(depth):
    mm = np.rint(depth * 1000).astype("<u2")
    return zlib.compress(Image.fromarray(mm).resize((640, 480), Image.NEAREST).tobytes(), 1)
