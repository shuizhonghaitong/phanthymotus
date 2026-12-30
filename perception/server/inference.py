#!/usr/bin/env python3
"""B-314 Clean branch_new Dual-Modality Streaming Action Recognition Server (MCP + ROS2).

Supports three config-driven modes (pure CPU ONNX Runtime, OMP=1, 0.00% GR3D):
  - pose_only:   MoveNet-Lightning (17 keypoints) -> PoseSTNet (100% background-invariant)
  - rgb_only:    2D Frame Encoder -> TemporalActionHead
  - dual_fusion: MoveNet-Lightning -> PoseSTNet + Person-Cropped 6ch Motion-RGB -> Late Fusion
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("ORT_INTRA_OPS", "1")

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String


_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
_BONES = [
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (5, 6), (11, 12), (5, 11), (6, 12),
    (0, 5), (0, 6),
]


def _softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(x - m)
    return e / float(np.sum(e) + 1e-12)


def extract_skeleton_features_np(kpts_yx_s: np.ndarray) -> np.ndarray:
    """Convert raw MoveNet (T, 17, 3) [y, x, score] to domain-invariant (T, 176) float32 features."""
    T = kpts_yx_s.shape[0]
    xy = np.stack([kpts_yx_s[..., 1], kpts_yx_s[..., 0]], axis=-1).astype(np.float32)
    sc = np.clip(kpts_yx_s[..., 2].astype(np.float32), 0.0, 1.0)

    mid_hip = 0.5 * (xy[:, 11] + xy[:, 12])
    mid_sho = 0.5 * (xy[:, 5] + xy[:, 6])
    hip_conf = np.minimum(sc[:, 11], sc[:, 12])
    sho_conf = np.minimum(sc[:, 5], sc[:, 6])

    valid_h = hip_conf > 0.15
    valid_s = sho_conf > 0.15
    if valid_h.any():
        anchor = np.median(mid_hip[valid_h], axis=0)
    elif valid_s.any():
        anchor = np.median(mid_sho[valid_s], axis=0)
    else:
        anchor = np.array([0.5, 0.5], dtype=np.float32)

    valid_torso = valid_h & valid_s
    if valid_torso.any():
        torso_len = float(np.median(np.linalg.norm(mid_sho[valid_torso] - mid_hip[valid_torso], axis=-1)))
    else:
        torso_len = 0.22
    scale = max(0.08, min(0.75, torso_len))

    xy_norm = np.clip((xy - anchor[None, None, :]) / scale, -5.0, 5.0)
    xy_rel = np.clip((xy - mid_hip[:, None, :]) / scale, -5.0, 5.0)
    vel = np.zeros_like(xy_norm)
    if T > 1:
        vel[1:] = np.clip(xy_norm[1:] - xy_norm[:-1], -3.0, 3.0)
    bones = np.stack([xy_norm[:, b] - xy_norm[:, a] for a, b in _BONES], axis=1)

    def dist(i: int, j: int) -> np.ndarray:
        return np.linalg.norm(xy_norm[:, i] - xy_norm[:, j], axis=-1, keepdims=True)

    def dist_pt(i: int, pt: np.ndarray) -> np.ndarray:
        return np.linalg.norm(xy_norm[:, i] - pt, axis=-1, keepdims=True)

    def cos_ang(a: int, b: int, c: int) -> np.ndarray:
        v1 = xy_norm[:, a] - xy_norm[:, b]
        v2 = xy_norm[:, c] - xy_norm[:, b]
        n1 = np.linalg.norm(v1, axis=-1, keepdims=True) + 1e-5
        n2 = np.linalg.norm(v2, axis=-1, keepdims=True) + 1e-5
        return np.sum(v1 * v2, axis=-1, keepdims=True) / (n1 * n2)

    mid_sho_n = 0.5 * (xy_norm[:, 5] + xy_norm[:, 6])
    mid_hip_n = 0.5 * (xy_norm[:, 11] + xy_norm[:, 12])
    sem = np.concatenate([
        dist(9, 0), dist(10, 0),
        dist(9, 3), dist(10, 4),
        dist_pt(9, mid_sho_n), dist_pt(10, mid_sho_n),
        dist_pt(9, mid_hip_n), dist_pt(10, mid_hip_n),
        dist(9, 10),
        cos_ang(5, 7, 9), cos_ang(6, 8, 10),
        cos_ang(11, 5, 7), cos_ang(12, 6, 8),
        cos_ang(11, 13, 15), cos_ang(12, 14, 16),
        (mid_sho_n[:, 1:2] - mid_hip_n[:, 1:2]),
        (mid_sho_n[:, 0:1] - mid_hip_n[:, 0:1]),
    ], axis=-1)

    disp = np.concatenate([
        mid_hip_n - mid_hip_n[0:1],
        xy_norm[:, 9] - xy_norm[0:1, 9],
        xy_norm[:, 10] - xy_norm[0:1, 10],
        xy_norm[:, 0] - xy_norm[0:1, 0],
    ], axis=-1)

    w_span = xy_norm[..., 0].max(axis=1, keepdims=True) - xy_norm[..., 0].min(axis=1, keepdims=True)
    h_span = xy_norm[..., 1].max(axis=1, keepdims=True) - xy_norm[..., 1].min(axis=1, keepdims=True)
    aspect = w_span / (h_span + 0.1)
    mean_c = sc.mean(axis=1, keepdims=True)
    bbox_f = np.concatenate([w_span, h_span, aspect, mean_c], axis=-1)

    feat = np.concatenate([
        xy_norm.reshape(T, 34),
        sc,
        xy_rel.reshape(T, 34),
        vel.reshape(T, 34),
        bones.reshape(T, 28),
        sem,
        disp,
        bbox_f,
    ], axis=-1).astype(np.float32)
    return np.nan_to_num(feat, nan=0.0, posinf=5.0, neginf=-5.0)


def compute_person_crop(rgb: np.ndarray, kpts_yx_s: Optional[np.ndarray], out_size: int) -> np.ndarray:
    """Crop tightly around detected person (with generous padding for hands/objects) and resize."""
    H, W = rgb.shape[:2]
    if kpts_yx_s is not None:
        valid = kpts_yx_s[:, 2] > 0.18
        if int(valid.sum()) >= 4:
            ys = kpts_yx_s[valid, 0] * H
            xs = kpts_yx_s[valid, 1] * W
            y1, y2 = float(ys.min()), float(ys.max())
            x1, x2 = float(xs.min()), float(xs.max())
            bw = max(x2 - x1, 0.25 * W)
            bh = max(y2 - y1, 0.35 * H)
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            side = max(bw * 1.65, bh * 1.35)
            ix1 = max(0, int(round(cx - 0.5 * side)))
            iy1 = max(0, int(round(cy - 0.5 * side)))
            ix2 = min(W, int(round(cx + 0.5 * side)))
            iy2 = min(H, int(round(cy + 0.5 * side)))
            if (ix2 - ix1) >= 32 and (iy2 - iy1) >= 32:
                crop = rgb[iy1:iy2, ix1:ix2]
                return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)


class StreamingActionEngine:
    """Thread-safe pure-CPU ONNX Runtime engine supporting pose_only, rgb_only, and dual_fusion."""

    def __init__(self, models_dir: str) -> None:
        mdir = Path(models_dir)
        cfg_path = mdir / "model_config.json"
        cls_path = mdir / "classes.json"

        self.cfg: Dict[str, Any] = {}
        if cfg_path.is_file():
            self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        self.mode: str = str(self.cfg.get("mode", "rgb_only"))
        self.img_size: int = int(self.cfg.get("img_size", 192))
        self.rgb_in_channels: int = int(self.cfg.get("rgb_in_channels", 3))
        self.none_idx: int = int(self.cfg.get("none_idx", 37))
        self.min_frames_emit: int = int(self.cfg.get("min_frames_emit", 5))
        self.max_buffer_len: int = int(self.cfg.get("max_buffer_len", 24))
        self.early_stride: int = int(self.cfg.get("early_stride", 2))
        self.late_stride: int = int(self.cfg.get("late_stride", 2))
        self.rgb_stride: int = int(self.cfg.get("rgb_stride", 3))
        self.early_cutoff: int = int(self.cfg.get("early_cutoff", 12))
        self.none_margin: float = float(self.cfg.get("none_margin", 0.0))
        self.min_score: float = float(self.cfg.get("min_score", 0.12))
        self.ema_alpha: float = float(self.cfg.get("ema_alpha", 0.55))
        self.temp_scale: float = float(self.cfg.get("temp_scale", 1.0))
        self.pose_weight: float = float(self.cfg.get("pose_weight", 0.55))
        self.rgb_weight: float = float(self.cfg.get("rgb_weight", 0.45))
        self.movinet_weight: float = float(self.cfg.get("movinet_weight", 0.65))
        self.movinet2_weight: float = float(self.cfg.get("movinet2_weight", 0.35))
        self.use_person_crop: bool = bool(self.cfg.get("use_person_crop", True))
        self.clip_len: int = int(self.cfg.get("clip_len", 16))
        self.movinet_min_frames: int = int(self.cfg.get("movinet_min_frames", 12))
        self.movinet_emit_stride: int = int(self.cfg.get("movinet_emit_stride", 18))
        self.wait_for_movinet: bool = bool(self.cfg.get("wait_for_movinet", True))
        self.dual_view: bool = bool(self.cfg.get("dual_view", False))

        cls_raw = json.loads(cls_path.read_text(encoding="utf-8"))
        cls_list = sorted(cls_raw["classes"], key=lambda c: int(c["id"]))
        self.id_to_en: List[str] = [str(c["activity"]) for c in cls_list]
        self.id_to_zh: List[str] = [str(c["activity_zh"]) for c in cls_list]

        threads = max(1, int(os.environ.get("ORT_INTRA_OPS", "1")))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._lock = threading.Lock()
        self._alpha_192 = np.full((192, 192, 1), 255, dtype=np.uint8)

        self.movenet_sess = None
        self.pose_head_sess = None
        self.enc_sess = None
        self.rgb_head_sess = None
        self.movinet_sess = None
        self.movinet2_sess = None

        if self.mode in ("pose_only", "dual_fusion", "movinet_pose_fusion", "tri_movinet_pose"):
            self.movenet_sess = ort.InferenceSession(str(mdir / "movenet_lightning.onnx"), so, providers=["CPUExecutionProvider"])
            self.movenet_in = self.movenet_sess.get_inputs()[0].name
            self.pose_head_sess = ort.InferenceSession(str(mdir / "pose_stnet.onnx"), so, providers=["CPUExecutionProvider"])
            self.pose_head_in = self.pose_head_sess.get_inputs()[0].name
            d_rgba = np.zeros((1, 192, 192, 4), dtype=np.uint8)
            self.movenet_sess.run(None, {self.movenet_in: d_rgba})
            self.pose_head_sess.run(None, {self.pose_head_in: np.zeros((1, 6, 176), dtype=np.float32)})

        if self.mode in ("rgb_only", "dual_fusion"):
            self.enc_sess = ort.InferenceSession(str(mdir / "frame_encoder.onnx"), so, providers=["CPUExecutionProvider"])
            self.enc_in = self.enc_sess.get_inputs()[0].name
            self.rgb_head_sess = ort.InferenceSession(str(mdir / "temporal_head.onnx"), so, providers=["CPUExecutionProvider"])
            self.rgb_head_in = self.rgb_head_sess.get_inputs()[0].name
            d_img = np.zeros((1, self.rgb_in_channels, self.img_size, self.img_size), dtype=np.float32)
            emb = self.enc_sess.run(None, {self.enc_in: d_img})[0]
            self.rgb_head_sess.run(None, {self.rgb_head_in: np.repeat(emb[:, None, :], 4, axis=1).astype(np.float32)})

        if self.mode in ("movinet_only", "movinet_pose_fusion", "tri_movinet_pose"):
            self.movinet_sess = ort.InferenceSession(str(mdir / "movinet.onnx"), so, providers=["CPUExecutionProvider"])
            self.movinet_in = self.movinet_sess.get_inputs()[0].name
            d_vid = np.zeros((1, 3, self.clip_len, self.img_size, self.img_size), dtype=np.float32)
            self.movinet_sess.run(None, {self.movinet_in: d_vid})

        if self.mode == "tri_movinet_pose":
            self.movinet2_sess = ort.InferenceSession(str(mdir / "movinet2.onnx"), so, providers=["CPUExecutionProvider"])
            self.movinet2_in = self.movinet2_sess.get_inputs()[0].name
            d_vid2 = np.zeros((1, 3, self.clip_len, self.img_size, self.img_size), dtype=np.float32)
            self.movinet2_sess.run(None, {self.movinet2_in: d_vid2})

    def decode_jpeg_rgb(self, jpeg_bytes: bytes) -> Optional[np.ndarray]:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def run_movenet(self, rgb: np.ndarray) -> np.ndarray:
        im = cv2.resize(rgb, (192, 192), interpolation=cv2.INTER_AREA)
        rgba = np.concatenate([im, self._alpha_192], axis=-1)[None, ...]
        with self._lock:
            y = self.movenet_sess.run(None, {self.movenet_in: rgba})[0]
        return y.reshape(17, 3).astype(np.float32)

    def classify_pose_seq(self, kpts_list: List[np.ndarray]) -> np.ndarray:
        n = len(kpts_list)
        if n > self.max_buffer_len:
            idxs = np.linspace(0, n - 1, self.max_buffer_len).round().astype(int)
            arr = np.stack([kpts_list[i] for i in idxs], axis=0)
        else:
            arr = np.stack(kpts_list, axis=0)
        feat = extract_skeleton_features_np(arr)[None, ...]
        with self._lock:
            logits = self.pose_head_sess.run(None, {self.pose_head_in: feat})[0]
        return logits[0].astype(np.float32)

    def encode_rgb_frame(self, rgb: np.ndarray, kpts: Optional[np.ndarray], prev_crop_f32: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        crop = compute_person_crop(rgb, kpts, self.img_size) if self.use_person_crop else cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        crop_f32 = crop.astype(np.float32) * (1.0 / 255.0)
        x_rgb = (np.transpose(crop_f32, (2, 0, 1))[None, ...] - _MEAN) / _STD
        if self.rgb_in_channels == 6:
            if prev_crop_f32 is None:
                diff = np.zeros_like(crop_f32)
            else:
                diff = np.clip((crop_f32 - prev_crop_f32) * 2.5, -1.0, 1.0)
            x_diff = np.transpose(diff, (2, 0, 1))[None, ...]
            x = np.concatenate([x_rgb, x_diff], axis=1).astype(np.float32)
        else:
            x = x_rgb.astype(np.float32)
        with self._lock:
            emb = self.enc_sess.run(None, {self.enc_in: x})[0]
        return emb[0].astype(np.float32), crop_f32

    def classify_rgb_seq(self, embeds: List[np.ndarray]) -> np.ndarray:
        n = len(embeds)
        if n > self.max_buffer_len:
            idxs = np.linspace(0, n - 1, self.max_buffer_len).round().astype(int)
            seq = np.stack([embeds[i] for i in idxs], axis=0)[None, ...]
        else:
            seq = np.stack(embeds, axis=0)[None, ...]
        with self._lock:
            logits = self.rgb_head_sess.run(None, {self.rgb_head_in: seq.astype(np.float32)})[0]
        return logits[0].astype(np.float32)

    def classify_movinet_frames(self, frames_u8: List[np.ndarray], use_second: bool = False) -> np.ndarray:
        n = len(frames_u8)
        idxs = np.linspace(0, n - 1, self.clip_len).round().astype(int)
        clip = np.stack([frames_u8[i] for i in idxs], axis=0).astype(np.float32) * (1.0 / 255.0)
        vid = np.transpose(clip, (3, 0, 1, 2))[None, ...].astype(np.float32)
        sess = self.movinet2_sess if use_second else self.movinet_sess
        in_name = self.movinet2_in if use_second else self.movinet_in
        with self._lock:
            logits = sess.run(None, {in_name: vid})[0]
        return logits[0].astype(np.float32)


class TopicStreamState:
    def __init__(self) -> None:
        self.frame_count: int = 0
        self.kpts: List[np.ndarray] = []
        self.embeds: List[np.ndarray] = []
        self.rgb_frames: List[np.ndarray] = []
        self.full_frames: List[np.ndarray] = []
        self.movinet_calls: int = 0
        self.prev_crop_f32: Optional[np.ndarray] = None
        self.last_pose_logits: Optional[np.ndarray] = None
        self.last_rgb_logits: Optional[np.ndarray] = None
        self.last_movinet_logits: Optional[np.ndarray] = None
        self.last_movinet1_logits: Optional[np.ndarray] = None
        self.last_movinet2_logits: Optional[np.ndarray] = None
        self.ema_logits: Optional[np.ndarray] = None
        self.lock = threading.Lock()


class PosePerceptionNode(Node):
    def __init__(self, engine: StreamingActionEngine) -> None:
        super().__init__("b314_pose_perception")
        self.engine = engine
        self._streams: Dict[str, Tuple[Any, Any, TopicStreamState]] = {}
        self._streams_lock = threading.Lock()

    def start_topic(self, topic: str) -> Dict[str, Any]:
        with self._streams_lock:
            if topic in self._streams:
                self._stop_topic_locked(topic)
            state = TopicStreamState()
            pub = self.create_publisher(String, f"{topic}/poses", QoSProfile(depth=10))
            sub = self.create_subscription(
                CompressedImage,
                topic,
                lambda msg, t=topic, s=state, p=pub: self._on_frame(t, s, p, msg),
                QoSProfile(depth=2),
            )
            self._streams[topic] = (sub, pub, state)
        return {"status": "started", "input_topic": topic, "output_topic": f"{topic}/poses"}

    def stop_topic(self, topic: str) -> Dict[str, Any]:
        with self._streams_lock:
            self._stop_topic_locked(topic)
        return {"status": "stopped", "input_topic": topic}

    def _stop_topic_locked(self, topic: str) -> None:
        item = self._streams.pop(topic, None)
        if item is None:
            return
        sub, pub, state = item
        try:
            self.destroy_subscription(sub)
        except Exception:
            pass
        try:
            self.destroy_publisher(pub)
        except Exception:
            pass
        with state.lock:
            state.kpts.clear()
            state.embeds.clear()
            state.rgb_frames.clear()
            state.full_frames.clear()
            state.movinet_calls = 0
            state.prev_crop_f32 = None
            state.last_pose_logits = None
            state.last_rgb_logits = None
            state.last_movinet_logits = None
            state.last_movinet1_logits = None
            state.last_movinet2_logits = None
            state.ema_logits = None

    def _should_sample_pose(self, frame_idx: int) -> bool:
        e = self.engine
        if frame_idx < e.early_cutoff:
            return (frame_idx % e.early_stride) == 0
        return ((frame_idx - e.early_cutoff) % e.late_stride) == 0

    def _should_sample_rgb(self, frame_idx: int) -> bool:
        e = self.engine
        if e.mode == "rgb_only":
            return self._should_sample_pose(frame_idx)
        return (frame_idx % e.rgb_stride) == 0

    def _on_frame(self, topic: str, state: TopicStreamState, pub: Any, msg: Any) -> None:
        with state.lock:
            fidx = state.frame_count
            state.frame_count += 1

        e = self.engine
        do_pose = (e.mode in ("pose_only", "dual_fusion", "movinet_pose_fusion", "tri_movinet_pose")) and self._should_sample_pose(fidx)
        do_rgb = (e.mode in ("rgb_only", "dual_fusion")) and self._should_sample_rgb(fidx)
        do_mov_buf = (e.mode in ("movinet_only", "movinet_pose_fusion", "tri_movinet_pose")) and ((fidx % 2) == 0)
        if not do_pose and not do_rgb and not do_mov_buf:
            return

        t0 = time.perf_counter()
        rgb = e.decode_jpeg_rgb(bytes(msg.data))
        if rgb is None:
            return

        cur_kpt: Optional[np.ndarray] = None
        if do_pose:
            cur_kpt = e.run_movenet(rgb)
            with state.lock:
                state.kpts.append(cur_kpt)
                kpts_copy = list(state.kpts)
            if len(kpts_copy) >= e.min_frames_emit:
                p_lg = e.classify_pose_seq(kpts_copy)
                with state.lock:
                    state.last_pose_logits = p_lg

        if do_rgb:
            with state.lock:
                prev_crop = state.prev_crop_f32
                if cur_kpt is None and state.kpts:
                    cur_kpt = state.kpts[-1]
            emb, crop_f32 = e.encode_rgb_frame(rgb, cur_kpt, prev_crop)
            with state.lock:
                state.prev_crop_f32 = crop_f32
                state.embeds.append(emb)
                embeds_copy = list(state.embeds)
            if len(embeds_copy) >= max(4, e.min_frames_emit - 2):
                r_lg = e.classify_rgb_seq(embeds_copy)
                with state.lock:
                    state.last_rgb_logits = r_lg

        if do_mov_buf:
            with state.lock:
                if cur_kpt is None and state.kpts:
                    cur_kpt = state.kpts[-1]
            full_fr = cv2.resize(rgb, (e.img_size, e.img_size), interpolation=cv2.INTER_AREA)
            crop = compute_person_crop(rgb, cur_kpt, e.img_size) if (e.use_person_crop and cur_kpt is not None) else full_fr
            need_full = e.dual_view or (e.mode == "tri_movinet_pose")
            with state.lock:
                state.rgb_frames.append(crop)
                if need_full:
                    state.full_frames.append(full_fr)
                n_buf = len(state.rgb_frames)
                frames_copy = list(state.rgb_frames)
                full_copy = list(state.full_frames) if need_full else []
                m_calls = state.movinet_calls
            should_run_mov = (fidx >= e.movinet_min_frames) and (
                (fidx == e.movinet_min_frames) or ((fidx - e.movinet_min_frames) % e.movinet_emit_stride == 0)
            )
            if should_run_mov and n_buf >= 3:
                if e.mode == "tri_movinet_pose":
                    # Staggered dual-MoViNet: alternate full_frame (m1) and person_crop (m2) to halve burst latency!
                    if (m_calls % 2) == 0:
                        m1 = e.classify_movinet_frames(full_copy, use_second=False)
                        with state.lock:
                            state.last_movinet1_logits = m1
                            m2 = state.last_movinet2_logits
                    else:
                        m2 = e.classify_movinet_frames(frames_copy, use_second=True)
                        with state.lock:
                            state.last_movinet2_logits = m2
                            m1 = state.last_movinet1_logits
                    if m1 is not None and m2 is not None:
                        m_lg = (e.movinet_weight * m1 + e.movinet2_weight * m2) / max(1e-5, e.movinet_weight + e.movinet2_weight)
                    else:
                        m_lg = m1 if m1 is not None else m2
                else:
                    use_full_now = e.dual_view and (m_calls % 2 == 1) and len(full_copy) >= 3
                    m_lg = e.classify_movinet_frames(full_copy if use_full_now else frames_copy)
                with state.lock:
                    state.movinet_calls += 1
                    state.last_movinet_logits = m_lg

        with state.lock:
            p_lg = state.last_pose_logits
            r_lg = state.last_rgb_logits
            m_lg = state.last_movinet_logits

        if e.mode == "pose_only":
            if p_lg is None:
                return
            fused = p_lg
        elif e.mode == "rgb_only":
            if r_lg is None:
                return
            fused = r_lg
        elif e.mode == "movinet_only":
            if m_lg is None:
                return
            fused = m_lg
        elif e.mode in ("movinet_pose_fusion", "tri_movinet_pose"):
            if e.wait_for_movinet and m_lg is None:
                return
            if m_lg is None and p_lg is None:
                return
            w_m = (e.movinet_weight + e.movinet2_weight) if e.mode == "tri_movinet_pose" else e.movinet_weight
            w_p = max(0.0, 1.0 - w_m)
            if m_lg is not None and p_lg is not None:
                fused = w_m * m_lg + w_p * p_lg
            else:
                fused = m_lg if m_lg is not None else p_lg
        else:
            if p_lg is None and r_lg is None:
                return
            if p_lg is not None and r_lg is not None:
                fused = e.pose_weight * p_lg + e.rgb_weight * r_lg
            else:
                fused = p_lg if p_lg is not None else r_lg

        with state.lock:
            if state.ema_logits is None:
                state.ema_logits = fused.copy()
            else:
                a = e.ema_alpha
                state.ema_logits = a * fused + (1.0 - a) * state.ema_logits
            cur_logits = state.ema_logits.copy()

        probs = _softmax(cur_logits / max(e.temp_scale, 1e-4))
        none_idx = e.none_idx
        none_prob = float(probs[none_idx])
        best_idx = int(np.argmax(probs))

        probs_no_none = probs.copy()
        probs_no_none[none_idx] = -1.0
        act_idx = int(np.argmax(probs_no_none))
        act_prob = float(probs_no_none[act_idx])

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if (best_idx == none_idx and (none_prob - act_prob) >= e.none_margin) or act_prob < e.min_score:
            payload = {
                "timestamp": round(time.time(), 4),
                "count": 0,
                "persons": [],
                "latency_ms": latency_ms,
            }
        else:
            payload = {
                "timestamp": round(time.time(), 4),
                "count": 1,
                "persons": [
                    {
                        "id": 1,
                        "position": [0.0, 0.0],
                        "activity": e.id_to_en[act_idx],
                        "activity_zh": e.id_to_zh[act_idx],
                        "activity_score": round(act_prob, 4),
                    }
                ],
                "latency_ms": latency_ms,
            }
        out_msg = String()
        out_msg.data = json.dumps(payload, ensure_ascii=False)
        pub.publish(out_msg)


def make_mcp_handler(node: PosePerceptionNode):
    class MCPHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/health", "/ready", "/"):
                self._send_json(200, {"status": "ok", "service": "b314_pose_perception"})
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
                return

            req_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            if method == "tools/list":
                self._send_json(200, {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [
                            {
                                "name": "pose",
                                "description": "Streaming human action recognition (126 classes)",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "action": {"type": "string", "enum": ["start", "stop"]},
                                        "input_topic": {"type": "string"},
                                    },
                                    "required": ["action", "input_topic"],
                                },
                            }
                        ]
                    },
                })
                return

            if method == "tools/call":
                name = params.get("name", "")
                args = params.get("arguments") or {}
                if name == "pose":
                    act = str(args.get("action", "")).strip().lower()
                    topic = str(args.get("input_topic", "")).strip()
                    if act == "start":
                        res = node.start_topic(topic)
                    elif act == "stop":
                        res = node.stop_topic(topic)
                    else:
                        res = {"status": "error", "message": f"unknown action: {act}"}
                    self._send_json(200, {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}]},
                    })
                    return

            self._send_json(200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Unsupported method: {method}"},
            })

    return MCPHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="B-314 Clean Dual-Modality Streaming Action Server")
    ap.add_argument("--models-dir", default="/models", help="Directory containing ONNX models and classes.json")
    ap.add_argument("--onnx", default=None, help="Optional legacy arg")
    ap.add_argument("--classes", default=None, help="Optional legacy arg")
    ap.add_argument("--mcp-port", type=int, default=None)
    ap.add_argument("--ws-port", type=int, default=None)
    args, _ = ap.parse_known_args()

    mcp_port = int(args.mcp_port or os.environ.get("MCP_PORT") or 15720)
    ws_port = int(args.ws_port or os.environ.get("WS_PORT") or 15721)
    _ = ws_port

    engine = StreamingActionEngine(args.models_dir)
    rclpy.init()
    node = PosePerceptionNode(engine)

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True, name="ros2_spin")
    spin_thread.start()

    class ReusableHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    server = ReusableHTTPServer(("0.0.0.0", mcp_port), make_mcp_handler(node))
    print(f"[b314_r105] MCP server listening on 0.0.0.0:{mcp_port} mode={engine.mode} models={args.models_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
