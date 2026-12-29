"""Diagnostic CLI for Golf Shot Tracer clips.

Runs 1–5 kHz audio transient detection, sky-clipping % measurement, optional 8x
contrast-boosted `bg - frame` diff PNG dumps, ONNX + 3-frame achromatic RGB delta
tracking, and anti-clubhead gate evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from tracer import OnnxGolfDetector, compute_sky_clipped_pct, detect_audio_impact, trace_video  # noqa: E402


def _dump_boosted_diffs(video_path: str, t0_sec: float | None, diff_out: Path) -> None:
    diff_out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if len(frames) < 10:
        return

    t0_idx = int(round((t0_sec or 0.0) * fps)) if t0_sec is not None else max(8, len(frames) // 2)
    t0_idx = max(8, min(len(frames) - 5, t0_idx))
    bg = np.median(np.stack(frames[max(0, t0_idx - 8) : t0_idx], axis=0), axis=0).astype(np.float32)

    for offset in range(0, min(6, len(frames) - t0_idx)):
        idx = t0_idx + offset
        diff = np.abs(bg - frames[idx].astype(np.float32))
        boosted = np.clip(diff * 8.0, 0, 255).astype(np.uint8)
        cv2.imwrite(str(diff_out / f"diff_t0+{offset}_f{idx}.png"), boosted)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose a golf swing video clip.")
    parser.add_argument("video", help="Path to MP4/MOV clip")
    parser.add_argument("--t0", type=float, default=None, help="Optional impact timestamp override (seconds)")
    parser.add_argument("--tee", default="", help="Optional normalized tee anchor x,y (e.g. 0.61,0.76)")
    parser.add_argument("--handedness", choices=["right", "left"], default="right")
    parser.add_argument("--diff-out", default="", help="Optional directory to write 8x contrast-boosted bg-frame PNGs")
    parser.add_argument("--out-mp4", default="", help="Optional output traced MP4 path")
    args = parser.parse_args()

    tee_norm = None
    if args.tee:
        parts = [float(p.strip()) for p in args.tee.split(",")]
        if len(parts) == 2:
            tee_norm = (parts[0], parts[1])

    audio_t0, audio_conf, audio_src = detect_audio_impact(args.video)
    cap = cv2.VideoCapture(args.video)
    ok, f0 = cap.read()
    cap.release()
    sky_pct = compute_sky_clipped_pct(cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)) if ok else 0.0

    if args.diff_out:
        _dump_boosted_diffs(args.video, args.t0 if args.t0 is not None else audio_t0, Path(args.diff_out))

    out_mp4 = args.out_mp4 or str(Path(tempfile.gettempdir()) / "diagnose_traced.mp4")
    det = OnnxGolfDetector()
    res = trace_video(
        args.video,
        out_mp4,
        det,
        tee_norm=tee_norm,
        handedness=args.handedness,
        t0_override_sec=args.t0,
    )
    a = res["analysis"]
    report = {
        "video": args.video,
        "provider": res["provider"],
        "elapsedMs": res["elapsedMs"],
        "audioImpactSec": audio_t0,
        "audioConfidence": round(audio_conf, 3),
        "impactSource": a["impactSource"],
        "impactTimeSec": round(a["impactTimeSec"], 3),
        "skyClippedPct": round(sky_pct, 1),
        "status": a["status"],
        "failureReason": a["failureReason"],
        "failureMessage": a["failureMessage"],
        "trackedCount": a["trackedCount"],
        "flightTimeSec": round(a["flightTimeSec"], 2),
        "estCarryMeters": a["estCarryMeters"],
        "rejectedTrackCount": a["rejectedTrackCount"],
        "candidateReports": a["candidateReports"][:8],
        "outputMp4": out_mp4,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
