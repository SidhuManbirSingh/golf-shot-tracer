"""Offline GPU-accelerated golf ball shot tracer using ONNX Runtime (DirectML/CPU) + OpenCV."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
from scipy.interpolate import make_smoothing_spline

MODELS_DIR = Path(__file__).resolve().parent.parent / "public" / "models"
MANIFEST_PATH = MODELS_DIR / "model_manifest.json"
DEFAULT_MODEL_PATH = MODELS_DIR / "golfball.onnx"


def load_model_manifest(manifest_path: str | Path = MANIFEST_PATH) -> dict[str, Any]:
    """Load versioned model manifest for easy hot-swapping."""
    p = Path(manifest_path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "version": "1.0.0",
        "name": "golfball",
        "activeOnnx": "golfball.onnx",
        "inputSize": 640,
    }


def resolve_active_model_path() -> tuple[Path, str]:
    """Resolve active ONNX model path from GOLF_MODEL_PATH env var or model_manifest.json."""
    env_override = os.environ.get("GOLF_MODEL_PATH")
    manifest = load_model_manifest()
    version = str(manifest.get("version", "1.0.0"))
    if env_override and os.path.exists(env_override):
        return Path(env_override), version
    active_name = str(manifest.get("activeOnnx", "golfball.onnx"))
    candidate = MODELS_DIR / active_name
    if candidate.exists():
        return candidate, version
    return DEFAULT_MODEL_PATH, version


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex string to OpenCV BGR tuple."""
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (22, 115, 249)  # default solar orange
    r = int(h[0:2], 16)
    g = int(h[2:4], 16)
    b = int(h[4:6], 16)
    return (b, g, r)


class OnnxGolfDetector:
    """NMS-free YOLO26n ONNX detector with DirectML GPU acceleration and CPU fallback."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        resolved_path, manifest_version = resolve_active_model_path()
        self.model_path = str(model_path if model_path is not None else resolved_path)
        self.model_version = manifest_version
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"ONNX model not found at {self.model_path}")

        avail = ort.get_available_providers()
        preferred = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        if not preferred:
            preferred = ["CPUExecutionProvider"]

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(self.model_path, sess_options=opts, providers=preferred)
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = int(load_model_manifest().get("inputSize", 640))

    def detect(
        self, bgr_img: np.ndarray, conf_thresh: float = 0.15
    ) -> list[tuple[float, float, float, float, float]]:
        """Run letterboxed 640x640 inference on a BGR image.

        Returns list of (cx, cy, w, h, conf) sorted by confidence descending.
        """
        h0, w0 = bgr_img.shape[:2]
        if h0 == 0 or w0 == 0:
            return []

        size = self.input_size
        scale = min(size / w0, size / h0)
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        resized = cv2.resize(bgr_img, (nw, nh), interpolation=cv2.INTER_LINEAR)

        pad_x = (size - nw) / 2.0
        pad_y = (size - nh) / 2.0
        top, bottom = int(round(pad_y - 0.1)), int(round(pad_y + 0.1))
        left, right = int(round(pad_x - 0.1)), int(round(pad_x + 0.1))

        canvas = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        if canvas.shape[0] != size or canvas.shape[1] != size:
            canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR)

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]

        outputs = self.session.run(None, {self.input_name: tensor})[0]
        detections: list[tuple[float, float, float, float, float]] = []

        if outputs.ndim == 3 and outputs.shape[1] == 5:
            # Standard YOLO raw head: (1, 5, 8400) -> [cx, cy, w, h, conf]
            preds = outputs[0].T  # (8400, 5)
            mask = preds[:, 4] >= conf_thresh
            filtered = preds[mask]
            if len(filtered) > 0:
                boxes_xywh = []
                scores = []
                for row in filtered:
                    cx_l, cy_l, bw_l, bh_l, conf = map(float, row[:5])
                    cx = (cx_l - left) / scale
                    cy = (cy_l - top) / scale
                    bw = max(1.0, bw_l / scale)
                    bh = max(1.0, bh_l / scale)
                    boxes_xywh.append([cx - bw * 0.5, cy - bh * 0.5, bw, bh])
                    scores.append(conf)
                indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, 0.45)
                if len(indices) > 0:
                    for idx in np.asarray(indices).ravel():
                        bx, by, bw, bh = boxes_xywh[int(idx)]
                        cx = max(0.0, min(float(w0), bx + bw * 0.5))
                        cy = max(0.0, min(float(h0), by + bh * 0.5))
                        detections.append((cx, cy, bw, bh, float(scores[int(idx)])))
        else:
            # End-to-end NMS-free head: (1, 300, 6) -> [x1, y1, x2, y2, conf, cls]
            preds = outputs[0] if outputs.ndim == 3 else outputs
            for row in preds:
                conf = float(row[4])
                if conf < conf_thresh:
                    continue
                x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                x1 = (x1 - left) / scale
                x2 = (x2 - left) / scale
                y1 = (y1 - top) / scale
                y2 = (y2 - top) / scale
                cx = max(0.0, min(float(w0), (x1 + x2) * 0.5))
                cy = max(0.0, min(float(h0), (y1 + y2) * 0.5))
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                detections.append((cx, cy, bw, bh, conf))

        detections.sort(key=lambda d: d[4], reverse=True)
        return detections


def _compute_stabilization(
    grays: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """4-DOF RANSAC Lucas-Kanade stabilization returning (to_world_M, to_frame_M) per frame."""
    n = len(grays)
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    cum_m: list[np.ndarray] = [ident.copy()]
    inv_m: list[np.ndarray] = [ident.copy()]

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )

    for t in range(1, n):
        prev_g = grays[t - 1]
        curr_g = grays[t]
        pts0 = cv2.goodFeaturesToTrack(
            prev_g, maxCorners=180, qualityLevel=0.02, minDistance=16, blockSize=7
        )
        step_m = ident.copy()
        if pts0 is not None and len(pts0) >= 8:
            pts1, status, _ = cv2.calcOpticalFlowPyrLK(prev_g, curr_g, pts0, None, **lk_params)
            if pts1 is not None and status is not None:
                good0 = pts0[status.ravel() == 1]
                good1 = pts1[status.ravel() == 1]
                if len(good0) >= 6:
                    # Transform from curr_g -> prev_g
                    m, _ = cv2.estimateAffinePartial2D(
                        good1, good0, method=cv2.RANSAC, ransacReprojThreshold=2.5
                    )
                    if m is not None and np.isfinite(m).all():
                        # Guard against degenerate scale
                        scale = float(np.hypot(m[0, 0], m[0, 1]))
                        if 0.90 <= scale <= 1.10:
                            step_m = m

        # Compose: world = cum_M[t-1] * step_M
        a = np.vstack([cum_m[t - 1], [0.0, 0.0, 1.0]])
        b = np.vstack([step_m, [0.0, 0.0, 1.0]])
        composed = (a @ b)[:2, :]
        cum_m.append(composed)
        inv_m.append(cv2.invertAffineTransform(composed))

    return cum_m, inv_m


def _to_world(cum_m: list[np.ndarray], t: int, x: float, y: float) -> tuple[float, float]:
    m = cum_m[t]
    return float(m[0, 0] * x + m[0, 1] * y + m[0, 2]), float(m[1, 0] * x + m[1, 1] * y + m[1, 2])


def _to_frame(inv_m: list[np.ndarray], t: int, wx: float, wy: float) -> tuple[float, float]:
    m = inv_m[t]
    return float(m[0, 0] * wx + m[0, 1] * wy + m[0, 2]), float(m[1, 0] * wx + m[1, 1] * wy + m[1, 2])


def _patch_max(gray: np.ndarray, px: float, py: float, r: int = 4) -> float:
    h, w = gray.shape
    x1, x2 = max(0, int(round(px)) - r), min(w, int(round(px)) + r + 1)
    y1, y2 = max(0, int(round(py)) - r), min(h, int(round(py)) + r + 1)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return float(gray[y1:y2, x1:x2].max())


def _find_impact_frame(
    grays: list[np.ndarray],
    inv_m: list[np.ndarray],
    wx: float,
    wy: float,
    n: int,
) -> tuple[int, float]:
    """Scan early..late frames to find the exact departure frame t0 and brightness drop."""
    early_vals = []
    for t in range(1, min(14, n), 2):
        px, py = _to_frame(inv_m, t, wx, wy)
        early_vals.append(_patch_max(grays[t], px, py, r=5))

    late_start = max(int(n * 0.80), n - 20)
    late_vals = []
    for t in range(late_start, n - 1, 2):
        px, py = _to_frame(inv_m, t, wx, wy)
        late_vals.append(_patch_max(grays[t], px, py, r=5))

    drop = (float(np.median(early_vals)) - float(np.median(late_vals))) if (early_vals and late_vals) else 0.0
    base = float(np.median(early_vals)) if early_vals else 200.0
    thresh = base - max(12.0, drop * 0.45)

    t0 = 4
    gone_streak = 0
    for t in range(4, n - 8):
        px, py = _to_frame(inv_m, t, wx, wy)
        val = _patch_max(grays[t], px, py, r=5)
        if val >= thresh:
            t0 = t
            gone_streak = 0
        else:
            gone_streak += 1
            if gone_streak >= 8 and t0 >= 8:
                break
    return t0, drop


def _find_vanished_tee_dot(
    grays: list[np.ndarray],
    cum_m: list[np.ndarray],
    inv_m: list[np.ndarray],
    w: int,
    h: int,
    n: int,
) -> tuple[float, float, int, float] | None:
    """Fallback tee finder when YOLO misses a tiny 3-4px ball on the mat."""
    my1, my2 = int(h * 0.52), int(h * 0.90)
    mx1, mx2 = int(w * 0.35), int(w * 0.65)
    ref_t = min(4, n - 1)
    g0 = grays[ref_t][my1:my2, mx1:mx2]
    _, mask = cv2.threshold(g0, 175, 255, cv2.THRESH_BINARY)
    num_l, _, stats, centroids = cv2.connectedComponentsWithStats(mask)

    best_cand: tuple[float, float, float] | None = None
    best_score = -1.0
    for k in range(1, num_l):
        area = stats[k, cv2.CC_STAT_AREA]
        bw, bh = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        if area < 2 or area > 120 or max(bw, bh) / max(1, min(bw, bh)) > 2.5:
            continue
        cx, cy = mx1 + float(centroids[k][0]), my1 + float(centroids[k][1])
        wx, wy = _to_world(cum_m, ref_t, cx, cy)
        early_vals = [
            _patch_max(grays[t], *_to_frame(inv_m, t, wx, wy), r=4)
            for t in range(1, min(14, n), 2)
        ]
        late_vals = [
            _patch_max(grays[t], *_to_frame(inv_m, t, wx, wy), r=4)
            for t in range(int(n * 0.45), int(n * 0.78), 4)
        ]
        if early_vals and late_vals:
            drop = float(np.median(early_vals)) - float(np.median(late_vals))
            if drop > best_score:
                best_score = drop
                best_cand = (wx, wy, drop)

    if best_cand and best_cand[2] >= 15.0:
        wx, wy, drop = best_cand
        t0, _ = _find_impact_frame(grays, inv_m, wx, wy, n)
        return wx, wy, t0, drop
    return None


def _find_tee_and_impact(
    frames: list[np.ndarray],
    grays: list[np.ndarray],
    cum_m: list[np.ndarray],
    inv_m: list[np.ndarray],
    detector: OnnxGolfDetector,
    w: int,
    h: int,
    tee_norm: tuple[float, float] | None,
) -> tuple[float, float, int]:
    """Locate the struck ball on the tee (world coords) and departure frame t0."""
    n = len(frames)
    if tee_norm is not None:
        wx, wy = _to_world(cum_m, 0, tee_norm[0] * w, tee_norm[1] * h)
        t0, _ = _find_impact_frame(grays, inv_m, wx, wy, n)
        return wx, wy, t0

    # Auto-detect via YOLO on early frames + lower-half crop, rejecting stationary tray balls
    candidates: list[tuple[float, float, float, float]] = []
    probe_frames = [t for t in (0, 4, 8, 12, 20, 30) if t < n]
    for t in probe_frames:
        # Full frame (wide tee zone)
        for cx, cy, bw, bh, conf in detector.detect(frames[t], conf_thresh=0.18):
            if 0.50 * h <= cy <= 0.94 * h and 0.15 * w <= cx <= 0.85 * w:
                wx, wy = _to_world(cum_m, t, cx, cy)
                candidates.append((wx, wy, conf, t))

        # Bottom-center zoomed crop for small tee balls
        cy1, cy2 = int(h * 0.50), int(h * 0.92)
        cx1, cx2 = int(w * 0.25), int(w * 0.75)
        crop = frames[t][cy1:cy2, cx1:cx2]
        for lx, ly, bw, bh, conf in detector.detect(crop, conf_thresh=0.15):
            wx, wy = _to_world(cum_m, t, cx1 + lx, cy1 + ly)
            candidates.append((wx, wy, conf, t))

    # Deduplicate world-space candidates and score by early-vs-late disappearance (tray-ball filter)
    clusters: list[tuple[float, float, float]] = []
    for wx, wy, conf, _ in candidates:
        if any(np.hypot(wx - ex, wy - ey) < 18.0 for ex, ey, _ in clusters):
            continue
        t0_c, drop = _find_impact_frame(grays, inv_m, wx, wy, n)
        # Prefer balls that actually leave (drop >= 14), penalize persistent tray balls
        center_bonus = 1.0 - min(1.0, abs(wx - 0.5 * w) / (0.35 * w))
        score = drop + conf * 35.0 + center_bonus * 12.0
        if drop >= 14.0:
            clusters.append((wx, wy, score))

    if clusters:
        clusters.sort(key=lambda c: c[2], reverse=True)
        best_wx, best_wy, _ = clusters[0]
        t0, _ = _find_impact_frame(grays, inv_m, best_wx, best_wy, n)
        return best_wx, best_wy, t0

    vanished = _find_vanished_tee_dot(grays, cum_m, inv_m, w, h, n)
    if vanished is not None:
        return vanished[0], vanished[1], vanished[2]

    # Last-resort fallback: bottom-center mat region
    return float(w * 0.50), float(h * 0.74), max(2, min(n - 10, int(n * 0.35)))


def _temporal_peak_in_roi(
    grays: list[np.ndarray],
    cum_m: list[np.ndarray],
    inv_m: list[np.ndarray],
    t: int,
    pred_wx: float,
    pred_wy: float,
    gate_r: float,
    w: int,
    h: int,
) -> tuple[float, float, float] | None:
    """Bidirectional 3-frame temporal innovation on stabilized grayscale patches."""
    n = len(grays)
    if t <= 0 or t >= n - 1:
        return None

    px, py = _to_frame(inv_m, t, pred_wx, pred_wy)
    r = int(min(140, max(28, gate_r)))
    x1, x2 = max(0, int(round(px)) - r), min(w, int(round(px)) + r + 1)
    y1, y2 = max(0, int(round(py)) - r), min(h, int(round(py)) + r + 1)
    if x2 - x1 < 12 or y2 - y1 < 12:
        return None

    # Warp prev & next into frame t coordinates around ROI using world transforms
    curr_patch = grays[t][y1:y2, x1:x2].astype(np.float32)

    def _shift_frame_to_t(src_t: int) -> np.ndarray:
        # Approximate local translation between src_t and t at ROI center
        swx, swy = _to_world(cum_m, t, (x1 + x2) * 0.5, (y1 + y2) * 0.5)
        sx, sy = _to_frame(inv_m, src_t, swx, swy)
        dx = sx - (x1 + x2) * 0.5
        dy = sy - (y1 + y2) * 0.5
        m = np.array([[1.0, 0.0, -(x1 + dx)], [0.0, 1.0, -(y1 + dy)]], dtype=np.float32)
        return cv2.warpAffine(grays[src_t], m, (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR).astype(np.float32)

    prev_patch = _shift_frame_to_t(t - 1)
    next_patch = _shift_frame_to_t(t + 1)

    bg_median = float(np.median(curr_patch))
    if bg_median >= 165.0:
        # Overcast white sky: ball is darker than local white sky
        diff = np.minimum(prev_patch, next_patch) - curr_patch
    else:
        # Night / blue sky / turf: ball is brighter than background
        diff = curr_patch - np.maximum(prev_patch, next_patch)

    diff = np.maximum(0.0, diff)
    # Suppress single-pixel sensor noise
    diff_blur = cv2.GaussianBlur(diff, (3, 3), 0)
    # Penalize peaks far from predicted position so off-axis clubhead swing doesn't hijack the track
    yy, xx = np.mgrid[y1:y2, x1:x2]
    px_pred, py_pred = _to_frame(inv_m, t, pred_wx, pred_wy)
    dist_map = np.hypot(xx - px_pred, yy - py_pred).astype(np.float32)
    score_map = diff_blur - 0.25 * dist_map
    _, max_score, _, max_loc = cv2.minMaxLoc(score_map)
    max_val = float(diff_blur[max_loc[1], max_loc[0]])
    if max_val < 14.0 or max_score < 2.0:
        return None

    fx = float(x1 + max_loc[0])
    fy = float(y1 + max_loc[1])
    wx, wy = _to_world(cum_m, t, fx, fy)
    if np.hypot(wx - pred_wx, wy - pred_wy) > gate_r:
        return None
    return wx, wy, float(max_val)


def trace_video(
    video_path: str | Path,
    output_mp4_path: str | Path,
    detector: OnnxGolfDetector,
    tee_norm: tuple[float, float] | None = None,
    landing_norm: tuple[float, float] | None = None,
    tracer_color: str = "#f97316",
    tracer_style: str = "both",
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Run full stabilized YOLO + temporal-innovation golf shot trace and export H.264 MP4."""
    t_start = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video file.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0

    frames: list[np.ndarray] = []
    grays: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()

    n = len(frames)
    if n < 10:
        raise ValueError("Video is too short (fewer than 10 frames).")
    duration_sec = n / fps
    if duration_sec > 16.5:
        raise ValueError(f"Video is {duration_sec:.1f}s long. Please trim to <= 15 seconds.")

    h, w = frames[0].shape[:2]
    if progress_cb:
        progress_cb(15, "Stabilizing camera motion...")

    cum_m, inv_m = _compute_stabilization(grays)

    if progress_cb:
        progress_cb(30, "Locating ball on tee...")

    tee_wx, tee_wy, t0 = _find_tee_and_impact(frames, grays, cum_m, inv_m, detector, w, h, tee_norm)

    if progress_cb:
        progress_cb(45, "Tracking ball flight...")

    # Detect bright/overcast sky automatically
    sky_patch = grays[0][int(h * 0.05) : int(h * 0.35), :]
    is_bright_sky = float(np.mean(sky_patch)) >= 160.0 if sky_patch.size > 0 else False
    min_diff = 7 if is_bright_sky else 11
    min_lum = 90 if is_bright_sky else 120

    def _make_roi(cx_n: float, cy_n: float, rw_n: float, rh_n: float) -> tuple[float, float, float, float]:
        rw_c = min(1.0, rw_n)
        rh_c = min(1.0, rh_n)
        rx = max(0.0, min(1.0 - rw_c, cx_n - rw_c * 0.5))
        ry = max(0.0, min(1.0 - rh_c, cy_n - rh_c * 0.5))
        return (rx, ry, rw_c, rh_c)

    def _get_roi_candidates(
        t_idx: int,
        roi_norm: tuple[float, float, float, float],
        allow_streak: bool,
    ) -> list[tuple[float, float, float, str]]:
        rx, ry, rw_n, rh_n = roi_norm
        x1 = max(0, min(w - 16, int(round(rx * w))))
        y1 = max(0, min(h - 16, int(round(ry * h))))
        x2 = min(w, max(x1 + 16, int(round((rx + rw_n) * w))))
        y2 = min(h, max(y1 + 16, int(round((ry + rh_n) * h))))
        out: list[tuple[float, float, float, str]] = []

        # 1) YOLO in ROI
        crop_bgr = frames[t_idx][y1:y2, x1:x2]
        for lx, ly, bw, bh, conf in detector.detect(crop_bgr, conf_thresh=0.04):
            if max(bw / w, bh / h) > 0.12:
                continue
            cwx, cwy = _to_world(cum_m, t_idx, x1 + lx, y1 + ly)
            out.append((cwx / w, cwy / h, conf, "yolo"))

        # 2) Stabilized 3-frame Top-Hat blobs in ROI
        if 0 < t_idx < n - 1:
            swx, swy = _to_world(cum_m, t_idx, (x1 + x2) * 0.5, (y1 + y2) * 0.5)

            def _warp_roi(src_t: int) -> np.ndarray:
                sx, sy = _to_frame(inv_m, src_t, swx, swy)
                dx = sx - (x1 + x2) * 0.5
                dy = sy - (y1 + y2) * 0.5
                m = np.array([[1.0, 0.0, -(x1 + dx)], [0.0, 1.0, -(y1 + dy)]], dtype=np.float32)
                return cv2.warpAffine(grays[src_t], m, (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR).astype(np.float32)

            curr_p = grays[t_idx][y1:y2, x1:x2].astype(np.float32)
            prev_p = _warp_roi(t_idx - 1)
            next_p = _warp_roi(t_idx + 1)
            if is_bright_sky:
                diff_p = np.maximum(0.0, np.minimum(prev_p, next_p) - curr_p)
                bmask = (diff_p >= min_diff).astype(np.uint8) * 255
            else:
                diff_p = np.maximum(0.0, curr_p - np.maximum(prev_p, next_p))
                bmask = ((diff_p >= min_diff) & (curr_p >= min_lum)).astype(np.uint8) * 255

            num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(bmask)
            max_area = 500 if allow_streak else 95
            max_asp = 11.0 if allow_streak else 3.5
            for k in range(1, num_l):
                area = int(stats[k, cv2.CC_STAT_AREA])
                bw_c = int(stats[k, cv2.CC_STAT_WIDTH])
                bh_c = int(stats[k, cv2.CC_STAT_HEIGHT])
                asp = max(bw_c, bh_c) / max(1, min(bw_c, bh_c))
                if area < 2 or area > max_area or asp > max_asp:
                    continue
                bx = x1 + float(centroids[k][0])
                by = y1 + float(centroids[k][1])
                peak = float(diff_p[labels == k].max())
                bwx, bwy = _to_world(cum_m, t_idx, bx, by)
                out.append((bwx / w, bwy / h, min(0.95, peak / 80.0), "tophat"))

        return out

    tee_wx_n, tee_wy_n = tee_wx / w, tee_wy / h
    cur_wx, cur_wy = tee_wx_n, tee_wy_n
    vx, vy = 0.0, 0.0
    gravity = 0.0015
    prev_r = 0.0
    det_norm: list[tuple[int, float, float, str]] = [(t0, tee_wx_n, tee_wy_n, "tee")]

    # Stage 1: Launch Window (first ~0.45s from t0)
    for t in range(t0 + 1, n):
        dt_sec = (t - t0) / fps
        if dt_sec > 0.45:
            break
        tx_px, ty_px = _to_frame(inv_m, t, cur_wx * w, cur_wy * h)
        tx_cur, ty_cur = tx_px / w, ty_px / h
        if len(det_norm) == 1:
            roi = (
                max(0.0, tx_cur - 0.10),
                max(0.0, ty_cur - 0.28),
                0.36,
                0.26,
            )
        else:
            p_px, p_py = _to_frame(inv_m, t, (cur_wx + vx) * w, (cur_wy + vy + 0.5 * gravity) * h)
            roi = _make_roi(p_px / w, p_py / h, 0.26, 0.22)

        cands = _get_roi_candidates(t, roi, allow_streak=(dt_sec <= 0.25))
        valid: list[tuple[float, float, float, str, float]] = []
        for cwx, cwy, score, src in cands:
            if cwx < tee_wx_n - 0.06 or cwy >= cur_wy - 0.003:
                continue
            r_tee = float(np.hypot(cwx - tee_wx_n, cwy - tee_wy_n))
            if r_tee <= prev_r + 0.006:
                continue
            if len(det_norm) == 1:
                if r_tee < 0.02 or r_tee > 0.28:
                    continue
                rank = score + (0.4 if src == "yolo" else 0.0) - 1.5 * r_tee
            else:
                dist = float(np.hypot(cwx - (cur_wx + vx), cwy - (cur_wy + vy)))
                if dist > 0.14:
                    continue
                rank = score + (0.4 if src == "yolo" else 0.0) + (1.0 - dist / 0.14)
            valid.append((cwx, cwy, score, src, rank))

        if valid:
            valid.sort(key=lambda x: x[4], reverse=True)
            bwx, bwy, _, bsrc, _ = valid[0]
            df = max(1, t - det_norm[-1][0])
            vx = (bwx - cur_wx) / df
            vy = (bwy - cur_wy) / df
            cur_wx, cur_wy = bwx, bwy
            prev_r = float(np.hypot(cur_wx - tee_wx_n, cur_wy - tee_wy_n))
            det_norm.append((t, cur_wx, cur_wy, bsrc))

    # Stage 2: Sliding-box follow all the way through the LAST frame of the video
    # (carry/1st-bounce is detected separately so we never cut off late visible frames!)
    missed = 0
    if len(det_norm) >= 2:
        start_follow = det_norm[-1][0] + 1
        for t in range(start_follow, n):
            vx *= 0.985
            vy = vy * 0.985 + gravity
            pred_wx = cur_wx + vx
            pred_wy = cur_wy + vy
            px_f, py_f = _to_frame(inv_m, t, pred_wx * w, pred_wy * h)
            px_n, py_n = px_f / w, py_f / h

            # Keep ROI clamped inside visible frame so we continue checking until the very last frame
            search_cx = max(0.08, min(0.92, px_n))
            search_cy = max(0.08, min(0.92, py_n))
            box_size = 0.25 if missed < 3 else (0.35 if missed < 10 else 0.45)
            roi = _make_roi(search_cx, search_cy, box_size, box_size * (w / h))
            cands = _get_roi_candidates(t, roi, allow_streak=False)

            gate = 0.08 + min(missed, 16) * 0.015
            near = [
                (cwx, cwy, score, src, float(np.hypot(cwx - pred_wx, cwy - pred_wy)))
                for cwx, cwy, score, src in cands
                if cwy < tee_wy_n - 0.02 and float(np.hypot(cwx - pred_wx, cwy - pred_wy)) <= gate
            ]
            if near:
                near.sort(
                    key=lambda x: (1.0 if x[3] == "yolo" else 0.45) * x[2] - 5.0 * x[4],
                    reverse=True,
                )
                bwx, bwy, _, bsrc, _ = near[0]
                alpha = 0.55
                vx = (1.0 - alpha) * vx + alpha * (bwx - cur_wx)
                vy = (1.0 - alpha) * vy + alpha * (bwy - cur_wy)
                cur_wx, cur_wy = bwx, bwy
                det_norm.append((t, cur_wx, cur_wy, bsrc))
                missed = 0
            else:
                missed += 1
                # Coast along damped prediction without breaking so late re-acquisitions are caught
                if missed <= 12:
                    cur_wx, cur_wy = pred_wx, pred_wy

    detections: list[tuple[int, float, float, str]] = [
        (dt_t, nwx * w, nwy * h, src) for dt_t, nwx, nwy, src in det_norm
    ]

    if progress_cb:
        progress_cb(75, "Fitting trajectory & rendering...")

    # Optional user landing anchor override
    if landing_norm is not None:
        l_t = detections[-1][0] if len(detections) > 1 else min(n - 1, t0 + int(fps * 1.1))
        lwx, lwy = _to_world(cum_m, min(n - 1, l_t), landing_norm[0] * w, landing_norm[1] * h)
        detections.append((l_t, lwx, lwy, "tee"))

    # Detect 1st bounce separately for carry distance while still keeping ALL tracked frames in the arc
    bounce_idx = len(detections) - 1
    if len(detections) >= 5:
        apex_det_i = int(np.argmin([d[2] for d in detections]))
        for k in range(max(apex_det_i + 2, 3), len(detections) - 1):
            dy_prev = detections[k][2] - detections[k - 1][2]
            dy_next = detections[k + 1][2] - detections[k][2]
            if dy_prev > h * 0.001 and dy_next <= h * 0.0003:
                bounce_idx = k
                break

    carry_end_t = detections[bounce_idx][0] if len(detections) > 1 else min(n - 1, t0 + max(12, int(fps * 0.9)))
    end_t = detections[-1][0] if len(detections) > 1 else carry_end_t
    if end_t <= t0 + 2:
        end_t = min(n - 1, t0 + max(12, int(fps * 0.9)))
        carry_end_t = end_t

    # Smooth spline / quadratic fit
    ts = np.array([d[0] for d in detections], dtype=np.float64)
    wxs = np.array([d[1] for d in detections], dtype=np.float64)
    wys = np.array([d[2] for d in detections], dtype=np.float64)

    # Deduplicate monotonic timestamps for spline
    uniq_t, uniq_idx = np.unique(ts, return_index=True)
    ts_u, wxs_u, wys_u = uniq_t, wxs[uniq_idx], wys[uniq_idx]
    sample_ts = np.arange(t0, end_t + 1, dtype=np.float64)

    if len(ts_u) >= 4:
        try:
            spl_x = make_smoothing_spline(ts_u, wxs_u, lam=max(1.0, len(ts_u) * 2.5))
            spl_y = make_smoothing_spline(ts_u, wys_u, lam=max(1.0, len(ts_u) * 2.5))
            curve_wx = spl_x(sample_ts)
            curve_wy = spl_y(sample_ts)
        except Exception:
            px_coef = np.polyfit(ts_u, wxs_u, deg=min(2, len(ts_u) - 1))
            py_coef = np.polyfit(ts_u, wys_u, deg=min(2, len(ts_u) - 1))
            curve_wx = np.polyval(px_coef, sample_ts)
            curve_wy = np.polyval(py_coef, sample_ts)
    elif len(ts_u) >= 2:
        px_coef = np.polyfit(ts_u, wxs_u, deg=min(2, len(ts_u) - 1))
        py_coef = np.polyfit(ts_u, wys_u, deg=min(2, len(ts_u) - 1))
        curve_wx = np.polyval(px_coef, sample_ts)
        curve_wy = np.polyval(py_coef, sample_ts)
    else:
        # Synthetic fallback arc if only tee was found
        s = (sample_ts - t0) / max(1.0, end_t - t0)
        curve_wx = tee_wx + s * (w * 0.04)
        curve_wy = tee_wy - 4.0 * (h * 0.38) * s * (1.0 - s)

    # Anchor start at exact tee
    curve_wx[0] = tee_wx
    curve_wy[0] = tee_wy

    flight_time_sec = float(max(0.0, (carry_end_t - t0) / fps))
    est_carry_m = int(max(10, min(320, round(41.5 * (flight_time_sec ** 1.25))))) if len(detections) >= 4 else None
    bounce_wx, bounce_wy = detections[bounce_idx][1], detections[bounce_idx][2]

    # Render traced H.264 MP4 via imageio-ffmpeg
    bgr_color = hex_to_bgr(tracer_color)
    os.makedirs(os.path.dirname(str(output_mp4_path)), exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(output_mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    det_by_t = {d[0]: d for d in detections}
    for t in range(n):
        canvas = frames[t].copy()
        if t >= t0:
            upto = min(len(sample_ts), (t - t0) + 1)
            pts_f = np.array(
                [_to_frame(inv_m, t, float(curve_wx[i]), float(curve_wy[i])) for i in range(upto)],
                dtype=np.int32,
            )
            if tracer_style in ("both", "line") and len(pts_f) >= 2:
                overlay = canvas.copy()
                cv2.polylines(overlay, [pts_f], False, bgr_color, max(6, int(w * 0.012)), cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)
                cv2.polylines(canvas, [pts_f], False, bgr_color, max(3, int(w * 0.005)), cv2.LINE_AA)
                cv2.polylines(canvas, [pts_f], False, (255, 255, 255), max(1, int(w * 0.002)), cv2.LINE_AA)
                hx, hy = int(pts_f[-1][0]), int(pts_f[-1][1])
                cv2.circle(canvas, (hx, hy), max(4, int(w * 0.007)), (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, (hx, hy), max(7, int(w * 0.011)), bgr_color, 2, cv2.LINE_AA)

            if tracer_style in ("both", "boxes"):
                for dt_t, dwx, dwy, src in detections:
                    if dt_t <= t:
                        bx, by = _to_frame(inv_m, t, dwx, dwy)
                        col = (56, 189, 248) if src == "tee" else ((74, 222, 128) if src == "yolo" else (250, 204, 21))
                        cv2.rectangle(canvas, (int(bx) - 7, int(by) - 7), (int(bx) + 7, int(by) + 7), col, 1, cv2.LINE_AA)

            if est_carry_m is not None and t >= carry_end_t:
                bpx, bpy = _to_frame(inv_m, t, bounce_wx, bounce_wy)
                cv2.circle(canvas, (int(bpx), int(bpy)), max(7, int(w * 0.011)), (0, 195, 255), 2, cv2.LINE_AA)
                cv2.putText(canvas, "1ST BOUNCE", (int(bpx) - 42, int(bpy) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 210, 255), 1, cv2.LINE_AA)
                badge = f"Carry: ~{est_carry_m}m ({flight_time_sec:.2f}s)"
                cv2.rectangle(canvas, (18, 18), (305, 58), (15, 23, 42), -1)
                cv2.putText(canvas, badge, (28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        proc.stdin.write(canvas.tobytes())

    proc.stdin.close()
    _, stderr_bytes = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg encoding failed: {stderr_bytes.decode(errors='ignore')[:300]}")

    apex_idx = int(np.argmin(curve_wy))
    frame_times = [float(t / fps) for t in range(n)]
    cum_dx_norm = [float(cum_m[t][0, 2] / w) for t in range(n)]
    cum_dy_norm = [float(cum_m[t][1, 2] / h) for t in range(n)]

    curve_world_points = [
        {"timeSec": float(sample_ts[i] / fps), "wx": float(curve_wx[i] / w), "wy": float(curve_wy[i] / h)}
        for i in range(len(sample_ts))
    ]
    tracked_world_boxes = [
        {"timeSec": float(dt_t / fps), "wx": float(dwx / w), "wy": float(dwy / h), "source": src}
        for dt_t, dwx, dwy, src in detections
    ]

    elapsed_ms = int((time.perf_counter() - t_start) * 1000)
    if progress_cb:
        progress_cb(100, "Done")

    return {
        "analysis": {
            "impactTimeSec": float(t0 / fps),
            "endTimeSec": float(end_t / fps),
            "carryEndTimeSec": float(carry_end_t / fps),
            "totalFrames": n,
            "flightTimeSec": flight_time_sec,
            "estCarryMeters": est_carry_m,
            "trackedCount": len(detections),
            "modelVersion": detector.model_version,
            "frameTimes": frame_times,
            "cumDxNorm": cum_dx_norm,
            "cumDyNorm": cum_dy_norm,
            "curveWorldPoints": curve_world_points,
            "trackedWorldBoxes": tracked_world_boxes,
            "impactNorm": {"x": float(curve_wx[0] / w), "y": float(curve_wy[0] / h)},
            "apexNorm": {"x": float(curve_wx[apex_idx] / w), "y": float(curve_wy[apex_idx] / h)},
            "landingNorm": {"x": float(curve_wx[-1] / w), "y": float(curve_wy[-1] / h)},
        },
        "provider": detector.active_provider,
        "elapsedMs": elapsed_ms,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python tracer.py <input_video> <output_mp4>")
        sys.exit(1)

    det = OnnxGolfDetector()
    print(f"Active ONNX provider: {det.active_provider}")
    res = trace_video(sys.argv[1], sys.argv[2], det)
    a = res["analysis"]
    print(
        f"Done in {res['elapsedMs']}ms | trackedCount={a['trackedCount']} | "
        f"flightTimeSec={a['flightTimeSec']:.2f}s | estCarryMeters={a['estCarryMeters']}m"
    )
