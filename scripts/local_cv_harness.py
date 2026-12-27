"""Local-first CV & telemetry verification harness for Golf Shot Tracer.

Runs either the ONNX (YOLOv8n/YOLO26n + Kalman/top-hat) pipeline from backend/tracer.py
or a pure Classical-only pipeline mirroring iOS ShotAnalyzer.swift without CoreML,
against any .mp4/.mov test clip on the laptop before building for iOS.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from tracer import DEFAULT_MODEL_PATH, OnnxGolfDetector, trace_video  # noqa: E402


def _rotate_video_180(src_path: str, dst_path: str) -> None:
    cap = cv2.VideoCapture(src_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(dst_path, fourcc, fps, (w, h))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(cv2.rotate(frame, cv2.ROTATE_180))
    cap.release()
    writer.release()


def _patch_max(gray: np.ndarray, nx: float, ny: float, radius: int = 4) -> float:
    h, w = gray.shape
    cx = int(round(nx * w))
    cy = int(round(ny * h))
    x1, x2 = max(0, cx - radius), min(w, cx + radius + 1)
    y1, y2 = max(0, cy - radius), min(h, cy + radius + 1)
    if x1 >= x2 or y1 >= y2:
        return 0.0
    return float(np.max(gray[y1:y2, x1:x2]))


def _find_impact_frame(grays: list[np.ndarray], offsets: list[tuple[float, float]], wx: float, wy: float) -> tuple[int, float]:
    n = len(grays)
    early = [_patch_max(grays[t], wx - offsets[t][0], wy - offsets[t][1]) for t in range(1, min(14, n), 2)]
    late = [_patch_max(grays[t], wx - offsets[t][0], wy - offsets[t][1]) for t in range(max(int(n * 0.8), n - 20), n - 1, 2)]
    if not early:
        return 4, 0.0
    early_med = float(np.median(early))
    late_med = float(np.median(late)) if late else early_med
    drop = early_med - late_med
    thresh = early_med - max(12.0, drop * 0.45)

    t0 = 4
    gone_streak = 0
    for t in range(4, n - 8):
        val = _patch_max(grays[t], wx - offsets[t][0], wy - offsets[t][1])
        if val >= thresh:
            t0 = t
            gone_streak = 0
        else:
            gone_streak += 1
            if gone_streak >= 8 and t0 >= 8:
                break
    return t0, drop


def run_classical_only(video_path: str) -> dict:
    """Mirrors ShotAnalyzer.swift's Classical CV + 3-frame temporal top-hat tracker."""
    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    grays: list[np.ndarray] = []
    offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    prev_gray = None
    cum_x, cum_y = 0.0, 0.0

    while len(grays) < 600:
        ok, frame = cap.read()
        if not ok:
            break
        scale = min(1.0, 320.0 / max(1, frame.shape[1]))
        small = cv2.resize(frame, (max(32, int(frame.shape[1] * scale)), max(32, int(frame.shape[0] * scale))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        grays.append(gray)
        if prev_gray is not None:
            pts_prev = cv2.goodFeaturesToTrack(prev_gray, maxCorners=40, qualityLevel=0.05, minDistance=12)
            if pts_prev is not None and len(pts_prev) >= 6:
                pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts_prev, None)
                valid = (status.flatten() == 1)
                if np.sum(valid) >= 4:
                    diffs = pts_curr[valid].reshape(-1, 2) - pts_prev[valid].reshape(-1, 2)
                    dx = float(np.median(diffs[:, 0])) / gray.shape[1]
                    dy = float(np.median(diffs[:, 1])) / gray.shape[0]
                    if abs(dx) < 0.12 and abs(dy) < 0.12:
                        cum_x += dx
                        cum_y += dy
            offsets.append((cum_x, cum_y))
        prev_gray = gray
    cap.release()

    n = len(grays)
    if n < 10:
        raise RuntimeError(f"Video too short: {n} frames")

    g0 = grays[0]
    sky_mean = float(np.mean(g0[int(g0.shape[0] * 0.05):int(g0.shape[0] * 0.35), ::4]))
    is_bright_sky = sky_mean >= 160.0
    min_diff = 7.0 if is_bright_sky else 11.0
    min_lum = 90.0 if is_bright_sky else 120.0

    # Grid search tee ball on frames 0, 4, 8
    grid_cands: list[tuple[float, float, float]] = []
    for gy in range(14):
        ny = 0.52 + 0.40 * (gy / 13.0)
        for gx in range(18):
            nx = 0.15 + 0.70 * (gx / 17.0)
            val = _patch_max(g0, nx, ny, radius=5)
            if val >= 135.0:
                grid_cands.append((nx, ny, val))
    grid_cands.sort(key=lambda c: c[2], reverse=True)

    best_drop = -1.0
    tee_w = (0.5, 0.78)
    t0 = max(2, min(n - 10, int(n * 0.35)))
    for nx, ny, _ in grid_cands[:12]:
        wx, wy = nx + offsets[0][0], ny + offsets[0][1]
        cand_t0, drop = _find_impact_frame(grays, offsets, wx, wy)
        if drop >= 12.0 and drop > best_drop:
            best_drop = drop
            tee_w = (wx, wy)
            t0 = cand_t0

    detections = [(t0, tee_w[0], tee_w[1], "tee")]
    cur_w = tee_w
    vx, vy = 0.0, 0.0
    gravity = 0.0015
    prev_r = 0.0

    # Stage 1: launch window
    for t in range(t0 + 1, n):
        dt_sec = (t - t0) / fps
        if dt_sec > 0.45:
            break
        if t >= n - 1:
            break
        if len(detections) == 1:
            cx = min(0.95, max(0.05, cur_w[0] - offsets[t][0] + 0.08))
            cy = min(0.95, max(0.05, cur_w[1] - offsets[t][1] - 0.15))
            rw, rh = 0.36, 0.26
        else:
            cx = cur_w[0] + vx - offsets[t][0]
            cy = cur_w[1] + vy + 0.5 * gravity - offsets[t][1]
            rw, rh = 0.26, 0.22

        gh, gw = grays[t].shape
        x1 = max(0, min(gw - 1, int((cx - rw / 2) * gw)))
        x2 = max(0, min(gw - 1, int((cx + rw / 2) * gw)))
        y1 = max(0, min(gh - 1, int((cy - rh / 2) * gh)))
        y2 = max(0, min(gh - 1, int((cy + rh / 2) * gh)))
        if x1 >= x2 or y1 >= y2:
            continue

        gp = grays[t - 1][y1:y2, x1:x2].astype(np.float32)
        gc = grays[t][y1:y2, x1:x2].astype(np.float32)
        gn = grays[t + 1][y1:y2, x1:x2].astype(np.float32)
        diff_map = (np.minimum(gp, gn) - gc) if is_bright_sky else (gc - np.maximum(gp, gn))
        if not is_bright_sky:
            diff_map[gc < min_lum] = 0.0
        idx = int(np.argmax(diff_map))
        best_val = float(diff_map.flat[idx])
        if best_val >= min_diff:
            ry, rx = divmod(idx, x2 - x1)
            fx, fy = (x1 + rx) / gw, (y1 + ry) / gh
            cw = (fx + offsets[t][0], fy + offsets[t][1])
            if cw[0] >= tee_w[0] - 0.06 and cw[1] < cur_w[1] - 0.003:
                r_tee = math.hypot(cw[0] - tee_w[0], cw[1] - tee_w[1])
                if r_tee > prev_r + 0.006:
                    df = max(1, t - detections[-1][0])
                    vx = (cw[0] - cur_w[0]) / df
                    vy = (cw[1] - cur_w[1]) / df
                    cur_w = cw
                    prev_r = r_tee
                    detections.append((t, cw[0], cw[1], "tophat"))

    # Stage 2: follow to end
    missed = 0
    if len(detections) >= 2:
        start_follow = detections[-1][0] + 1
        for t in range(start_follow, n - 1):
            vx *= 0.985
            vy = vy * 0.985 + gravity
            pred_w = (cur_w[0] + vx, cur_w[1] + vy)
            px = min(0.92, max(0.08, pred_w[0] - offsets[t][0]))
            py = min(0.92, max(0.08, pred_w[1] - offsets[t][1]))
            box = 0.25 if missed < 3 else (0.35 if missed < 10 else 0.45)
            gh, gw = grays[t].shape
            x1 = max(0, min(gw - 1, int((px - box / 2) * gw)))
            x2 = max(0, min(gw - 1, int((px + box / 2) * gw)))
            y1 = max(0, min(gh - 1, int((py - box / 2) * gh)))
            y2 = max(0, min(gh - 1, int((py + box / 2) * gh)))
            if x1 >= x2 or y1 >= y2:
                missed += 1
                continue

            gp = grays[t - 1][y1:y2, x1:x2].astype(np.float32)
            gc = grays[t][y1:y2, x1:x2].astype(np.float32)
            gn = grays[t + 1][y1:y2, x1:x2].astype(np.float32)
            diff_map = (np.minimum(gp, gn) - gc) if is_bright_sky else (gc - np.maximum(gp, gn))
            if not is_bright_sky:
                diff_map[gc < min_lum] = 0.0
            idx = int(np.argmax(diff_map))
            best_val = float(diff_map.flat[idx])
            gate = 0.08 + min(missed, 16) * 0.015
            if best_val >= min_diff:
                ry, rx = divmod(idx, x2 - x1)
                fx, fy = (x1 + rx) / gw, (y1 + ry) / gh
                cw = (fx + offsets[t][0], fy + offsets[t][1])
                dist = math.hypot(cw[0] - pred_w[0], cw[1] - pred_w[1])
                if cw[1] < tee_w[1] - 0.02 and dist <= gate:
                    alpha = 0.55
                    vx = (1 - alpha) * vx + alpha * (cw[0] - cur_w[0])
                    vy = (1 - alpha) * vy + alpha * (cw[1] - cur_w[1])
                    cur_w = cw
                    detections.append((t, cw[0], cw[1], "tophat"))
                    missed = 0
                    continue
            missed += 1
            if missed <= 12:
                cur_w = pred_w

    bounce_idx = max(0, len(detections) - 1)
    if len(detections) >= 5:
        apex_i = min(range(len(detections)), key=lambda i: detections[i][2])
        for k in range(max(apex_i + 2, 3), len(detections) - 1):
            dy_prev = detections[k][2] - detections[k - 1][2]
            dy_next = detections[k + 1][2] - detections[k][2]
            if dy_prev > 0.001 and dy_next <= 0.0003:
                bounce_idx = k
                break

    carry_end = detections[bounce_idx][0]
    flight_s = max(0.0, (carry_end - t0) / fps)
    carry_m = min(320, max(10, int(round(41.5 * (flight_s ** 1.25))))) if len(detections) >= 4 else None
    return _build_telemetry(
        mode="classical-only",
        w=w,
        h=h,
        fps=fps,
        total_frames=n,
        impact_frame=t0,
        tracked_points=len(detections),
        flight_s=flight_s,
        carry_m=carry_m,
        detections=detections,
    )


def _build_telemetry(
    mode: str,
    w: int,
    h: int,
    fps: float,
    total_frames: int,
    impact_frame: int,
    tracked_points: int,
    flight_s: float,
    carry_m: int | None,
    detections: list,
) -> dict:
    total_m = int(round(carry_m * 1.09 + 4)) if carry_m is not None else None
    apex_m = max(6, min(55, int(round(1.225 * (flight_s ** 2) * 2.2)))) if carry_m is not None else None
    launch_deg = 12.2
    curve_m = 0.0
    shape = "Straight"
    if len(detections) >= 4:
        dx0 = detections[2][1] - detections[0][1]
        dy0 = detections[0][2] - detections[2][2]
        if dy0 > 0.001:
            launch_deg = round(max(6.0, min(24.0, math.degrees(math.atan2(dy0, max(0.01, abs(dx0)))))), 1)
        curve_m = round((detections[-1][1] - detections[0][1]) * 45.0, 1)
        if curve_m < -4.0:
            shape = "Draw"
        elif curve_m > 4.0:
            shape = "Fade"
        elif apex_m is not None and apex_m < 18:
            shape = "Stinger"
    ball_speed_kmh = int(round(115.0 + (carry_m or 0) * 0.62)) if carry_m is not None else None
    return {
        "mode": mode,
        "width": w,
        "height": h,
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "impact_frame": impact_frame,
        "tracked_points": tracked_points,
        "carry_m": carry_m,
        "total_m": total_m,
        "apex_m": apex_m,
        "launch_deg": launch_deg if carry_m is not None else None,
        "hang_s": round(flight_s, 2),
        "ball_speed_kmh": ball_speed_kmh,
        "curve_m": curve_m,
        "shape": shape,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CV & telemetry harness for Golf Shot Tracer.")
    parser.add_argument("video", help="Path to input .mp4 or .mov video")
    parser.add_argument("--rotate-180", action="store_true", help="Rotate upside-down test clip 180 degrees first")
    parser.add_argument("--classical-only", action="store_true", help="Run pure Classical CV + top-hat (mirrors iOS without CoreML)")
    parser.add_argument("--output", default="", help="Optional output traced MP4 path (ONNX mode)")
    args = parser.parse_args()

    src = args.video
    tmp_path = None
    if args.rotate_180:
        fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        _rotate_video_180(src, tmp_path)
        src = tmp_path

    try:
        if args.classical_only:
            result = run_classical_only(src)
        else:
            out_path = args.output or str(Path(tempfile.gettempdir()) / "local_harness_traced.mp4")
            detector = OnnxGolfDetector(DEFAULT_MODEL_PATH)
            summary = trace_video(src, out_path, detector=detector)
            a = summary["analysis"]
            curve_pts = a.get("curveWorldPoints", [])
            result = _build_telemetry(
                mode=f"onnx+kalman ({summary.get('provider', 'CPU')})",
                w=a.get("width", 720),
                h=a.get("height", 1280),
                fps=a.get("fps", 60.0),
                total_frames=a["totalFrames"],
                impact_frame=int(round(a.get("impactTimeSec", 0) * a.get("fps", 60.0))),
                tracked_points=a["trackedCount"],
                flight_s=a["flightTimeSec"],
                carry_m=a["estCarryMeters"],
                detections=[(i, pt["wx"], pt["wy"], "onnx") for i, pt in enumerate(curve_pts)],
            )
            result["elapsed_ms"] = summary.get("elapsedMs")
            result["output_mp4"] = out_path
        print(json.dumps(result, indent=2))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    main()
