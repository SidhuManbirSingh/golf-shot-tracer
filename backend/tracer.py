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
from scipy.signal import butter, filtfilt

MODELS_DIR = Path(__file__).resolve().parent.parent / "public" / "models"
GATES_PATH = Path(__file__).resolve().parent.parent / "public" / "config" / "tracking_gates.json"
MANIFEST_PATH = MODELS_DIR / "model_manifest.json"
DEFAULT_MODEL_PATH = MODELS_DIR / "golfball.onnx"


def load_tracking_gates() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "searchWindowSec": 0.35,
        "dualPolarityWindowSec": 0.10,
        "preImpactBgFrames": 8,
        "defaultHandedness": "right",
        "launchAngleDeg": {"min": 6, "max": 89},
        "maxWrongDirectionNorm": 0.14,
        "maxLateralZigZagRatio": 1.65,
        "minVerticalFirstStepNorm": 0.045,
        "minLinkedDetections": 4,
        "maxBlobRadiusNorm": 0.06,
        "maxHoverDisplacementNorm": 0.012,
        "minOutwardDisplacementNorm": 0.05,
        "skyClippedThreshold": 250,
        "skyClippedWarnPct": 45,
        "achromaticMaxSatDiff": 65,
    }
    if GATES_PATH.exists():
        try:
            defaults.update(json.loads(GATES_PATH.read_text(encoding="utf-8")))
        except Exception:
            pass
    return defaults


def detect_audio_impact(video_path: str | Path) -> tuple[float | None, float, str]:
    """1–5 kHz bandpass RMS transient detector via ffmpeg + scipy. Degrades to motion_fallback."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    sr = 16000
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=12)
        if proc.returncode != 0 or len(proc.stdout) < sr * 4 // 5:
            return None, 0.0, "motion_fallback"
        pcm = np.frombuffer(proc.stdout, dtype=np.float32)
        if pcm.size < 400:
            return None, 0.0, "motion_fallback"
        b, a = butter(3, [1000.0 / (0.5 * sr), 5000.0 / (0.5 * sr)], btype="band")
        filtered = filtfilt(b, a, pcm.astype(np.float64))
        win = max(64, int(sr * 0.015))
        step = max(32, win // 2)
        rms_vals = []
        times = []
        for s in range(0, len(filtered) - win + 1, step):
            seg = filtered[s : s + win]
            rms_vals.append(float(np.sqrt(np.mean(seg * seg))))
            times.append((s + 0.5 * win) / sr)
        if len(rms_vals) < 6:
            return None, 0.0, "motion_fallback"
        arr = np.array(rms_vals, dtype=np.float64)
        med = max(1e-6, float(np.median(arr)))
        idx = int(np.argmax(arr))
        peak = float(arr[idx])
        ratio = peak / med
        if peak >= 0.015 and ratio >= 4.5:
            conf = float(min(0.99, max(0.5, (ratio - 4.0) / 16.0 + 0.5)))
            return float(times[idx]), conf, "audio"
    except Exception:
        pass
    return None, 0.0, "motion_fallback"


def compute_sky_clipped_pct(gray0: np.ndarray, threshold: int = 250) -> float:
    h, w = gray0.shape[:2]
    patch = gray0[int(h * 0.05) : int(h * 0.35), int(w * 0.20) : int(w * 0.85)]
    if patch.size == 0:
        return 0.0
    return float(np.mean(patch >= threshold) * 100.0)


def evaluate_candidate_track(
    points: list[tuple[int, float, float, str]],
    tee_wx_n: float,
    tee_wy_n: float,
    handedness: str = "right",
    gates: dict[str, Any] | None = None,
) -> tuple[bool, str | None, dict[str, float]]:
    """Pure anti-backswing, handedness, launch-angle, and anti-clubhead hover gate."""
    g = gates or load_tracking_gates()
    min_linked = int(g.get("minLinkedDetections", 4))
    min_ang = float(g.get("launchAngleDeg", {}).get("min", 6))
    max_ang = float(g.get("launchAngleDeg", {}).get("max", 89))
    max_wrong_dir = float(g.get("maxWrongDirectionNorm", 0.14))
    max_zigzag = float(g.get("maxLateralZigZagRatio", 1.65))
    min_vert_step = float(g.get("minVerticalFirstStepNorm", 0.045))
    min_outward = float(g.get("minOutwardDisplacementNorm", 0.05))
    max_hover = float(g.get("maxHoverDisplacementNorm", 0.012))

    if len(points) < min_linked:
        return False, "too_short", {"launchAngleDeg": 0.0, "outwardDisp": 0.0}

    first = points[0]
    last = points[-1]
    dx_total = last[1] - tee_wx_n
    dy_up = tee_wy_n - last[2]
    outward_disp = float(np.hypot(dx_total, dy_up))

    if handedness == "right" and dx_total < -max_wrong_dir:
        return False, "wrong_direction", {"launchAngleDeg": 90.0, "outwardDisp": outward_disp}
    if handedness == "left" and dx_total > max_wrong_dir:
        return False, "wrong_direction", {"launchAngleDeg": 90.0, "outwardDisp": outward_disp}

    x_path = float(sum(abs(points[i][1] - points[i - 1][1]) for i in range(1, len(points))))
    net_x = abs(last[1] - first[1])
    if len(points) >= 4 and x_path > max(0.045, max_zigzag * net_x):
        return False, "vertical_backswing", {"launchAngleDeg": 88.0, "outwardDisp": outward_disp}

    early = points[min(len(points) - 1, 2)]
    dx_early = abs(early[1] - first[1])
    dy_early = first[2] - early[2]
    launch_deg = 0.0 if dy_early <= 0 else float(np.degrees(np.arctan2(dy_early, max(0.002, dx_early))))

    if launch_deg > max_ang:
        return False, "vertical_backswing", {"launchAngleDeg": launch_deg, "outwardDisp": outward_disp}
    if launch_deg > 74.0 and (tee_wy_n - points[1][2]) < min_vert_step:
        return False, "vertical_backswing", {"launchAngleDeg": launch_deg, "outwardDisp": outward_disp}
    if launch_deg < min_ang and dy_up < 0.03:
        return False, "insufficient_displacement", {"launchAngleDeg": launch_deg, "outwardDisp": outward_disp}
    if outward_disp < min_outward or dy_up < 0.03:
        return False, "insufficient_displacement", {"launchAngleDeg": launch_deg, "outwardDisp": outward_disp}

    if len(points) >= 4:
        tail_move = float(np.hypot(points[-1][1] - points[-3][1], points[-1][2] - points[-3][2]))
        if tail_move < max_hover and outward_disp < 0.16:
            return False, "clubhead_hover_or_size", {"launchAngleDeg": launch_deg, "outwardDisp": outward_disp}

    return True, None, {"launchAngleDeg": launch_deg, "outwardDisp": outward_disp}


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


def _m3(m: np.ndarray) -> np.ndarray:
    return np.vstack([m, [0.0, 0.0, 1.0]])


def _find_tee_and_impact(
    frames: list[np.ndarray],
    grays: list[np.ndarray],
    cum_m: list[np.ndarray],
    inv_m: list[np.ndarray],
    detector: OnnxGolfDetector,
    w: int,
    h: int,
    tee_norm: tuple[float, float] | None,
) -> tuple[float, float, int, float]:
    """Locate the struck ball on the tee (world coords), motion-triggered impact t0, and baseline diameter D."""
    n = len(frames)
    if tee_norm is not None:
        wx, wy = _to_world(cum_m, 0, tee_norm[0] * w, tee_norm[1] * h)
        t0, _ = _find_impact_frame(grays, inv_m, wx, wy, n)
        return wx, wy, t0, 0.022

    # 1) Lower-half tee ball discovery (y in [0.50, 0.95]), measuring ball diameter D
    candidates: list[tuple[float, float, float, float, int]] = []
    step = max(1, n // 12)
    probe_frames = sorted(set([0, 4, 8, 12, 20, 30] + list(range(0, n, step))))
    probe_frames = [t for t in probe_frames if t < n]
    for t in probe_frames:
        # Full frame (lower half)
        for cx, cy, bw, bh, conf in detector.detect(frames[t], conf_thresh=0.18):
            if 0.50 * h <= cy <= 0.95 * h and 0.15 * w <= cx <= 0.85 * w:
                wx, wy = _to_world(cum_m, t, cx, cy)
                diam = max(bw / w, bh / h)
                candidates.append((wx, wy, conf, diam, t))

        # Bottom-center zoomed crop for tiny tee balls
        if t in (0, 4, 8, 12, 20, 30):
            cy1, cy2 = int(h * 0.50), int(h * 0.94)
            cx1, cx2 = int(w * 0.18), int(w * 0.82)
            crop = frames[t][cy1:cy2, cx1:cx2]
            for lx, ly, bw, bh, conf in detector.detect(crop, conf_thresh=0.16):
                wx, wy = _to_world(cum_m, t, cx1 + lx, cy1 + ly)
                diam = max(bw / w, bh / h)
                candidates.append((wx, wy, conf, diam, t))

    # Deduplicate world-space clusters, keeping hit count (static tee ball appears repeatedly) & max conf
    clusters: list[dict[str, Any]] = []
    for wx, wy, conf, diam, t in candidates:
        matched = None
        for cl in clusters:
            if np.hypot(wx - cl["wx"], wy - cl["wy"]) < max(24.0, w * 0.045):
                matched = cl
                break
        if matched is None:
            clusters.append({
                "wx": wx,
                "wy": wy,
                "conf_sum": conf,
                "max_conf": conf,
                "diam": diam,
                "count": 1,
                "times": [t],
            })
        else:
            cnt = matched["count"]
            matched["wx"] = (matched["wx"] * cnt + wx) / (cnt + 1)
            matched["wy"] = (matched["wy"] * cnt + wy) / (cnt + 1)
            matched["conf_sum"] += conf
            matched["max_conf"] = max(matched["max_conf"], conf)
            matched["diam"] = max(matched["diam"], diam)
            matched["count"] = cnt + 1
            matched["times"].append(t)

    # Filter out edge tray/bucket balls (prefer balls near the stance/center AND that actually disappear or launch)
    best_tee: tuple[float, float, int, float, float, float] | None = None
    for cl in clusters:
        wx, wy = cl["wx"], cl["wy"]
        diam = max(0.014, min(0.06, float(cl["diam"])))
        t0_drop, drop = _find_impact_frame(grays, inv_m, wx, wy, n)
        center_bonus = 1.0 - min(1.0, abs(wx - 0.52 * w) / (0.38 * w))
        # Reject stationary tray balls only if no drop AND far from center
        if drop < 14.0 and cl["count"] < 2:
            continue
        score = drop + cl["max_conf"] * 40.0 + min(cl["count"], 6) * 8.0 + center_bonus * 16.0
        if best_tee is None or score > best_tee[5]:
            best_tee = (wx, wy, t0_drop, diam, drop, score)

    if best_tee is None:
        vanished = _find_vanished_tee_dot(grays, cum_m, inv_m, w, h, n)
        if vanished is not None:
            return vanished[0], vanished[1], vanished[2], 0.022
        return float(w * 0.50), float(h * 0.74), max(2, min(n - 10, int(n * 0.35))), 0.022

    tee_wx, tee_wy, t0_drop, tee_diam, tee_drop, _ = best_tee

    # 2) Motion-triggered impact refinement (works on BOTH dark grass & bright white rubber tees!)
    # Check upward launch corridor right of the golfer (x in [tee_x - 0.04w, tee_x + 0.30w], y in [tee_y - 0.28h, tee_y - 0.04h])
    def _corridor_peak(t: int) -> tuple[float, float, float]:
        tx, ty = _to_frame(inv_m, t, tee_wx, tee_wy)
        x1 = max(0, int(tx - 0.04 * w))
        x2 = min(w, int(tx + 0.30 * w))
        y1 = max(0, int(ty - 0.28 * h))
        y2 = min(h, int(ty - 0.04 * h))
        if x2 - x1 < 16 or y2 - y1 < 16 or t <= 0 or t >= n - 1:
            return 0.0, 0.0, 0.0
        m_prev = _m3(inv_m[t]) @ _m3(cum_m[t - 1])
        m_next = _m3(inv_m[t]) @ _m3(cum_m[t + 1])
        shift_crop = np.array([[1.0, 0.0, -x1], [0.0, 1.0, -y1], [0.0, 0.0, 1.0]], dtype=np.float64)
        gp = cv2.warpAffine(grays[t - 1], (shift_crop @ m_prev)[:2], (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR).astype(np.float32)
        gn = cv2.warpAffine(grays[t + 1], (shift_crop @ m_next)[:2], (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR).astype(np.float32)
        gc = grays[t][y1:y2, x1:x2].astype(np.float32)
        diff = np.maximum(0.0, gc - np.maximum(gp, gn))
        mask = ((diff >= 32.0) & (gc >= 150.0)).astype(np.uint8) * 255
        nl, lb, st, ct = cv2.connectedComponentsWithStats(mask)
        best_pk, bx, by = 0.0, 0.0, 0.0
        for k in range(1, nl):
            area = int(st[k, cv2.CC_STAT_AREA])
            if area < 4 or area > 700:
                continue
            pk = float(diff[lb == k].max())
            if pk > best_pk:
                best_pk = pk
                bx = x1 + float(ct[k][0])
                by = y1 + float(ct[k][1])
        if best_pk <= 0.0:
            return 0.0, 0.0, 0.0
        bwx, bwy = _to_world(cum_m, t, bx, by)
        return best_pk, bwx, bwy

    # Confirm exact departure frame t0 where a real moving ball launches up-and-out (consecutive upward frames)
    motion_t0: int | None = None
    best_launch_score = 0.0
    # Scan near t0_drop when tee disappearance is strong (prevents practice-swing false triggers),
    # otherwise scan the full clip (white rubber tees stay bright after impact!)
    scan_start = max(4, t0_drop - 12) if tee_drop >= 35.0 else 4
    scan_end = min(n - 4, t0_drop + 12) if tee_drop >= 35.0 else max(10, n - 4)
    sky_patch = grays[0][int(h * 0.05) : int(h * 0.35), :]
    is_bright_sky = float(np.mean(sky_patch)) >= 160.0 if sky_patch.size > 0 else False
    if not is_bright_sky:
        for t in range(scan_start, scan_end):
            pk1, wx1, wy1 = _corridor_peak(t)
            if pk1 < 45.0:
                continue
            pk2, wx2, wy2 = _corridor_peak(t + 1)
            if pk2 < 45.0:
                continue
            dy = wy2 - wy1
            dx = wx2 - wx1
            r1 = float(np.hypot(wx1 - tee_wx, wy1 - tee_wy))
            r2 = float(np.hypot(wx2 - tee_wx, wy2 - tee_wy))
            # Must move upward & farther from tee with consistent outward direction (blocks clubhead waggle!)
            if dy < -0.012 * h and r2 > r1 + 0.01 * h and dx >= -0.02 * w:
                # Prefer frames where the tee ball itself changed/disappeared OR near drop frame
                prox_bonus = 25.0 if abs(t - t0_drop) <= 20 else 0.0
                # Check if ball stays absent from tee afterward (real strike vs backswing)
                tx0, ty0 = _to_frame(inv_m, t, tee_wx, tee_wy)
                t_pre = np.median([_patch_max(grays[k], *_to_frame(inv_m, k, tee_wx, tee_wy), r=4) for k in range(max(0, t - 10), t, 2)])
                t_post = np.median([_patch_max(grays[k], *_to_frame(inv_m, k, tee_wx, tee_wy), r=4) for k in range(t + 1, min(n, t + 12), 2)])
                tee_change = abs(float(t_pre) - float(t_post))
                # Also verify a 3rd frame continues smoothly (high-confidence ball flight!)
                pk3, wx3, wy3 = _corridor_peak(t + 2)
                cont_bonus = 0.0
                if pk3 >= 40.0 and wy3 < wy2 - 0.005 * h and np.hypot(wx3 - wx2, wy3 - wy2) > 0.008 * h:
                    cont_bonus = 60.0
                launch_score = pk1 + pk2 + cont_bonus + prox_bonus + tee_change * 0.5
                if launch_score > best_launch_score:
                    best_launch_score = launch_score
                    # Step back 1-2 frames toward tee to anchor exact impact moment
                    cand_t0 = max(0, t - 2)
                    motion_t0 = cand_t0

    if motion_t0 is not None and best_launch_score >= 165.0:
        return tee_wx, tee_wy, motion_t0, tee_diam

    return tee_wx, tee_wy, t0_drop, tee_diam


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
    handedness: str = "right",
    t0_override_sec: float | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Run full stabilized YOLO + achromatic 3-frame RGB delta + audio/motion impact trace."""
    t_start = time.perf_counter()
    gates = load_tracking_gates()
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
    sky_clipped_pct = compute_sky_clipped_pct(grays[0], int(gates.get("skyClippedThreshold", 250)))
    audio_t0_sec, audio_conf, impact_source = detect_audio_impact(video_path)
    if t0_override_sec is not None:
        impact_source = "manual"

    if progress_cb:
        progress_cb(15, "Stabilizing camera motion...")

    cum_m, inv_m = _compute_stabilization(grays)

    if progress_cb:
        progress_cb(30, "Locating ball on tee...")

    tee_wx, tee_wy, t0, tee_diam = _find_tee_and_impact(frames, grays, cum_m, inv_m, detector, w, h, tee_norm)
    if t0_override_sec is not None:
        t0 = max(1, min(n - 5, int(round(t0_override_sec * fps))))
    elif audio_t0_sec is not None:
        t0_audio = max(1, min(n - 5, int(round(audio_t0_sec * fps))))
        # Only snap to audio impact when it agrees within +-0.35s of visual tee departure
        # (prevents early mic bumps/mat taps from overriding a confirmed visual launch)
        if abs(t0_audio - t0) <= int(round(fps * 0.35)):
            t0 = t0_audio

    if progress_cb:
        progress_cb(45, "Tracking ball flight...")

    # Pre-impact static median background (frames t0-8..t0) for dual-polarity backlit diff
    bg_start = max(0, t0 - int(gates.get("preImpactBgFrames", 8)))
    pre_bg_bgr = (
        np.median(np.stack(frames[bg_start:t0], axis=0), axis=0).astype(np.float32)
        if t0 > bg_start
        else frames[0].astype(np.float32)
    )
    pre_bg_gray = cv2.cvtColor(pre_bg_bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Detect bright/overcast sky automatically
    sky_patch = grays[0][int(h * 0.05) : int(h * 0.35), :]
    is_bright_sky = float(np.mean(sky_patch)) >= 160.0 if sky_patch.size > 0 else False
    min_diff = 7 if is_bright_sky else 11
    min_lum = 90 if is_bright_sky else 120
    max_sat_diff = float(gates.get("achromaticMaxSatDiff", 65))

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
        for lx, ly, bw, bh, conf in detector.detect(crop_bgr, conf_thresh=0.05):
            if max(bw / w, bh / h) > 0.12:
                continue
            cwx, cwy = _to_world(cum_m, t_idx, x1 + lx, y1 + ly)
            out.append((cwx / w, cwy / h, conf, "yolo"))

        # 2) Full-affine stabilized 3-frame achromatic white RGB delta + dual-polarity backlit diff
        if 0 < t_idx < n - 1:
            shift_crop = np.array([[1.0, 0.0, -x1], [0.0, 1.0, -y1], [0.0, 0.0, 1.0]], dtype=np.float64)

            def _warp_roi_bgr(src_t: int) -> np.ndarray:
                m_warp = shift_crop @ _m3(inv_m[t_idx]) @ _m3(cum_m[src_t])
                return cv2.warpAffine(frames[src_t], m_warp[:2], (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR).astype(np.float32)

            curr_bgr = frames[t_idx][y1:y2, x1:x2].astype(np.float32)
            prev_bgr = _warp_roi_bgr(t_idx - 1)
            next_bgr = _warp_roi_bgr(t_idx + 1)
            curr_p = grays[t_idx][y1:y2, x1:x2].astype(np.float32)

            # Achromatic white RGB delta blended with grayscale diff (suppresses vivid yellow/green clutter)
            sat = np.max(curr_bgr, axis=2) - np.min(curr_bgr, axis=2)
            delta_rgb = curr_bgr - np.maximum(prev_bgr, next_bgr)
            white_delta = np.maximum(0.0, np.min(delta_rgb, axis=2))
            prev_p = cv2.cvtColor(prev_bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            next_p = cv2.cvtColor(next_bgr.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray_delta = np.maximum(0.0, curr_p - np.maximum(prev_p, next_p))
            blended_white = 0.60 * white_delta + 0.40 * gray_delta
            blended_white[sat > max_sat_diff] = 0.0

            if is_bright_sky:
                bg_min = np.minimum(prev_bgr, next_bgr)
                dark_rgb = np.maximum(0.0, np.min(bg_min - curr_bgr, axis=2))
                diff_p = np.maximum(dark_rgb, blended_white)
                # Pre-impact median bg - frame dual-polarity boost in first 0.10s
                if (t_idx - t0) / fps <= float(gates.get("dualPolarityWindowSec", 0.10)):
                    bg_crop = pre_bg_gray[y1:y2, x1:x2]
                    dual = np.maximum(0.0, np.abs(bg_crop - curr_p))
                    dual[bg_crop < 160.0] = 0.0
                    diff_p = np.maximum(diff_p, dual)
                bmask = (diff_p >= min_diff).astype(np.uint8) * 255
            else:
                diff_p = blended_white
                bmask = ((diff_p >= min_diff) & (curr_p >= min_lum)).astype(np.uint8) * 255

            num_l, labels, stats, centroids = cv2.connectedComponentsWithStats(bmask)
            max_area = 650 if allow_streak else 140
            max_asp = 11.0 if allow_streak else 4.0
            for k in range(1, num_l):
                area = int(stats[k, cv2.CC_STAT_AREA])
                bw_c = int(stats[k, cv2.CC_STAT_WIDTH])
                bh_c = int(stats[k, cv2.CC_STAT_HEIGHT])
                asp = max(bw_c, bh_c) / max(1, min(bw_c, bh_c))
                if area < 3 or area > max_area or asp > max_asp:
                    continue
                bx = x1 + float(centroids[k][0])
                by = y1 + float(centroids[k][1])
                peak = float(diff_p[labels == k].max())
                bwx, bwy = _to_world(cum_m, t_idx, bx, by)
                out.append((bwx / w, bwy / h, min(1.0, peak / 110.0), "tophat"))

        return out

    tee_wx_n, tee_wy_n = tee_wx / w, tee_wy / h
    gravity = 0.0012
    launch_frames = min(15, max(10, int(round(fps * 0.45))))
    search_end_t = min(n - 3, t0 + max(1, int(round(fps * float(gates.get("searchWindowSec", 0.35))))))

    det_norm: list[tuple[int, float, float, str]] = []
    search_radii_norm: list[tuple[int, float]] = []
    candidate_reports: list[dict[str, Any]] = []

    # Reject-and-continue loop over [t0, t0 + 0.35s]: never freeze on first backswing/clubhead track!
    for start_t in range(t0, search_end_t + 1):
        cur_wx, cur_wy = tee_wx_n, tee_wy_n
        vx, vy = 0.0, 0.0
        prev_r = 0.0
        attempt: list[tuple[int, float, float, str]] = [(start_t, tee_wx_n, tee_wy_n, "tee")]
        attempt_radii: list[tuple[int, float]] = []

        for t in range(start_t + 1, min(n, start_t + launch_frames + 1)):
            dt_frames = t - start_t
            tx_px, ty_px = _to_frame(inv_m, t, cur_wx * w, cur_wy * h)
            tx_cur, ty_cur = tx_px / w, ty_px / h
            if len(attempt) == 1:
                roi_cx = tx_cur + (0.12 if handedness == "right" else -0.12)
                roi = _make_roi(roi_cx, ty_cur - 0.16, 0.42, 0.28)
                attempt_radii.append((t, 0.14))
            else:
                df_step = max(1, t - attempt[-1][0])
                pred_wx = cur_wx + vx * df_step
                pred_wy = cur_wy + vy * df_step + 0.5 * gravity * (df_step ** 2)
                p_px, p_py = _to_frame(inv_m, t, pred_wx * w, pred_wy * h)
                roi_w = max(0.16, min(0.28, 6.0 * tee_diam))
                roi = _make_roi(p_px / w, p_py / h, roi_w, roi_w * (w / h))
                attempt_radii.append((t, roi_w * 0.5))

            cands = _get_roi_candidates(t, roi, allow_streak=(dt_frames <= 10))
            valid: list[tuple[float, float, float, str, float]] = []
            for cwx, cwy, score, src in cands:
                if handedness == "right" and cwx < tee_wx_n - 0.06:
                    continue
                if handedness == "left" and cwx > tee_wx_n + 0.06:
                    continue
                if cwy >= cur_wy - 0.002:
                    continue
                r_tee = float(np.hypot(cwx - tee_wx_n, cwy - tee_wy_n))
                if r_tee <= prev_r + 0.005:
                    continue
                if len(attempt) == 1:
                    if r_tee < 0.02 or r_tee > 0.30:
                        continue
                    if src == "tophat" and score < 0.35:
                        continue
                    src_bonus = 0.35 if (src == "tophat" and score >= 0.55) else (0.30 if src == "yolo" else 0.0)
                    rank = score + src_bonus - 0.6 * r_tee
                else:
                    df_step = max(1, t - attempt[-1][0])
                    pred_x = cur_wx + vx * df_step
                    pred_y = cur_wy + vy * df_step + 0.5 * gravity * (df_step ** 2)
                    dist = float(np.hypot(cwx - pred_x, cwy - pred_y))
                    gate_l = 0.14 if len(attempt) == 2 else 0.095
                    if dist > gate_l:
                        continue
                    src_bonus = 0.35 if (src == "tophat" and score >= 0.45) else (0.30 if src == "yolo" else 0.0)
                    rank = score + src_bonus + 1.0 * (1.0 - dist / gate_l)
                valid.append((cwx, cwy, score, src, rank))

            if valid:
                valid.sort(key=lambda x: x[4], reverse=True)
                bwx, bwy, _, bsrc, _ = valid[0]
                df = max(1, t - attempt[-1][0])
                new_vx = (bwx - cur_wx) / df
                new_vy = (bwy - cur_wy) / df
                if len(attempt) == 1:
                    vx, vy = new_vx * 0.60, new_vy * 0.60
                elif len(attempt) == 2:
                    vx, vy = new_vx * 0.85, new_vy * 0.85
                else:
                    vx = 0.35 * vx + 0.65 * new_vx
                    vy = 0.35 * vy + 0.65 * new_vy
                cur_wx, cur_wy = bwx, bwy
                prev_r = float(np.hypot(cur_wx - tee_wx_n, cur_wy - tee_wy_n))
                attempt.append((t, cur_wx, cur_wy, bsrc))

        accepted, reject_reason, metrics = evaluate_candidate_track(attempt, tee_wx_n, tee_wy_n, handedness, gates)
        candidate_reports.append({
            "startFrame": start_t,
            "points": len(attempt),
            "accepted": accepted,
            "rejectReason": reject_reason,
            **metrics,
        })
        if accepted:
            det_norm = attempt
            search_radii_norm = attempt_radii
            t0 = start_t
            break

    # Stage 2: Tight velocity-pushed circular/square ROI (~4x D) following ALL the way to final frame
    base_roi_diam = max(0.11, min(0.22, 4.0 * tee_diam))
    missed = 0
    if len(det_norm) >= 2:
        cur_wx, cur_wy = det_norm[-1][1], det_norm[-1][2]
        df_l = max(1, det_norm[-1][0] - det_norm[-2][0])
        vx = (cur_wx - det_norm[-2][1]) / df_l
        vy = (cur_wy - det_norm[-2][2]) / df_l
        start_follow = det_norm[-1][0] + 1
        for t in range(start_follow, n):
            vx *= 0.96
            vy = vy * 0.96 + gravity
            pred_wx = cur_wx + vx
            pred_wy = cur_wy + vy
            px_f, py_f = _to_frame(inv_m, t, pred_wx * w, pred_wy * h)
            px_n, py_n = px_f / w, py_f / h

            search_cx = max(0.05, min(0.95, px_n))
            search_cy = max(0.05, min(0.95, py_n))
            scale_mult = 1.0 if missed < 2 else (1.5 if missed < 6 else 2.0)
            box_w = min(0.40, base_roi_diam * scale_mult)
            roi = _make_roi(search_cx, search_cy, box_w, box_w * (w / h))
            search_radii_norm.append((t, box_w * 0.5))
            cands = _get_roi_candidates(t, roi, allow_streak=False)

            gate = (0.065 if missed < 2 else 0.095) + min(missed, 12) * 0.014
            near = [
                (cwx, cwy, score, src, float(np.hypot(cwx - pred_wx, cwy - pred_wy)))
                for cwx, cwy, score, src in cands
                if cwy < tee_wy_n - 0.02 and float(np.hypot(cwx - pred_wx, cwy - pred_wy)) <= gate
            ]
            if near:
                near.sort(
                    key=lambda x: (1.0 if x[3] == "tophat" and x[2] >= 0.45 else (0.95 if x[3] == "yolo" else 0.55)) * x[2] - 7.5 * x[4],
                    reverse=True,
                )
                bwx, bwy, _, bsrc, _ = near[0]
                alpha = 0.58
                vx = (1.0 - alpha) * vx + alpha * (bwx - cur_wx)
                vy = (1.0 - alpha) * vy + alpha * (bwy - cur_wy)
                cur_wx, cur_wy = bwx, bwy
                det_norm.append((t, cur_wx, cur_wy, bsrc))
                missed = 0
            else:
                missed += 1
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

    is_valid_track = len(detections) >= int(gates.get("minLinkedDetections", 4))
    accepted_report = next((c for c in candidate_reports if c.get("accepted")), None)
    if (
        is_valid_track
        and impact_source != "audio"
        and accepted_report is not None
        and float(accepted_report.get("launchAngleDeg", 0.0)) > 74.0
        and len(detections) < 8
    ):
        is_valid_track = False
        rejected_count = max(1, sum(1 for c in candidate_reports if not c["accepted"]) + 1)
    else:
        rejected_count = sum(1 for c in candidate_reports if not c["accepted"])
    failure_reason: str | None = None
    failure_message: str | None = None
    if not is_valid_track:
        if sky_clipped_pct >= float(gates.get("skyClippedWarnPct", 45)):
            failure_reason = "sky_overexposed"
            failure_message = f"No ball detected — Sky overexposed ({sky_clipped_pct:.0f}% clipped white sky)"
        elif rejected_count > 0:
            failure_reason = "filtered_backswing"
            failure_message = "No ball detected — Filtered out backswing / clubhead motion"
        elif impact_source != "audio":
            failure_reason = "no_audio_impact"
            failure_message = "No ball detected — No audio impact and low contrast past tee"
        else:
            failure_reason = "low_contrast"
            failure_message = "No ball detected — Low contrast past tee"

    if is_valid_track and len(ts_u) >= 4:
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
    elif is_valid_track and len(ts_u) >= 2:
        px_coef = np.polyfit(ts_u, wxs_u, deg=min(2, len(ts_u) - 1))
        py_coef = np.polyfit(ts_u, wys_u, deg=min(2, len(ts_u) - 1))
        curve_wx = np.polyval(px_coef, sample_ts)
        curve_wy = np.polyval(py_coef, sample_ts)
    else:
        # Honest no-ball state: never fabricate a synthetic Carry: ~18m arc!
        curve_wx = np.array([tee_wx], dtype=np.float64)
        curve_wy = np.array([tee_wy], dtype=np.float64)

    # Anchor start at exact tee
    curve_wx[0] = tee_wx
    curve_wy[0] = tee_wy

    flight_time_sec = float(max(0.0, (carry_end_t - t0) / fps)) if is_valid_track else 0.0
    est_carry_m = int(max(10, min(320, round(41.5 * (flight_time_sec ** 1.25))))) if is_valid_track else None
    bounce_wx, bounce_wy = (detections[bounce_idx][1], detections[bounce_idx][2]) if is_valid_track else (tee_wx, tee_wy)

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
        if not is_valid_track:
            if t >= t0:
                cv2.rectangle(canvas, (18, 18), (min(w - 18, 560), 58), (15, 23, 42), -1)
                cv2.putText(canvas, failure_message or "No ball detected", (28, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (113, 113, 255), 2, cv2.LINE_AA)
        elif t >= t0:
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
                # Live crisp tracking circle around the tracked ball center
                hx, hy = int(pts_f[-1][0]), int(pts_f[-1][1])
                ball_r = max(9, int(w * 0.018))
                cv2.circle(canvas, (hx, hy), ball_r + 2, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (hx, hy), ball_r, bgr_color, 2, cv2.LINE_AA)
                cv2.circle(canvas, (hx, hy), max(3, int(w * 0.005)), (255, 255, 255), -1, cv2.LINE_AA)

            if tracer_style in ("both", "boxes"):
                # Show velocity-pushed search ROI circle around the active tracked ball
                if t in det_by_t and t > t0:
                    _, dwx, dwy, _ = det_by_t[t]
                    cx_f, cy_f = _to_frame(inv_m, t, dwx, dwy)
                    roi_r = max(24, int(round(max(0.11, 4.0 * tee_diam) * w * 0.5)))
                    cv2.circle(canvas, (int(cx_f), int(cy_f)), roi_r, (255, 255, 255), 1, cv2.LINE_AA)
                for dt_t, dwx, dwy, src in detections:
                    if dt_t <= t:
                        bx, by = _to_frame(inv_m, t, dwx, dwy)
                        col = (56, 189, 248) if src == "tee" else ((74, 222, 128) if src == "yolo" else (250, 204, 21))
                        cv2.circle(canvas, (int(bx), int(by)), 5, col, 1, cv2.LINE_AA)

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

    apex_idx = int(np.argmin(curve_wy)) if len(curve_wy) > 0 else 0
    frame_times = [float(t / fps) for t in range(n)]
    cum_dx_norm = [float(cum_m[t][0, 2] / w) for t in range(n)]
    cum_dy_norm = [float(cum_m[t][1, 2] / h) for t in range(n)]

    curve_world_points = (
        [
            {"timeSec": float(sample_ts[i] / fps), "wx": float(curve_wx[i] / w), "wy": float(curve_wy[i] / h)}
            for i in range(min(len(sample_ts), len(curve_wx)))
        ]
        if is_valid_track
        else []
    )
    tracked_world_boxes = (
        [
            {"timeSec": float(dt_t / fps), "wx": float(dwx / w), "wy": float(dwy / h), "source": src}
            for dt_t, dwx, dwy, src in detections
        ]
        if is_valid_track
        else []
    )

    elapsed_ms = int((time.perf_counter() - t_start) * 1000)
    if progress_cb:
        progress_cb(100, "Done")

    return {
        "analysis": {
            "status": "tracked" if is_valid_track else "no_ball_detected",
            "failureReason": failure_reason,
            "failureMessage": failure_message,
            "impactSource": impact_source,
            "audioConfidence": audio_conf,
            "skyClippedPct": round(sky_clipped_pct, 1),
            "rejectedTrackCount": rejected_count,
            "candidateReports": candidate_reports,
            "impactTimeSec": float(t0 / fps),
            "endTimeSec": float(end_t / fps),
            "carryEndTimeSec": float(carry_end_t / fps),
            "totalFrames": n,
            "flightTimeSec": flight_time_sec,
            "estCarryMeters": est_carry_m,
            "trackedCount": len(detections) if is_valid_track else 0,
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
