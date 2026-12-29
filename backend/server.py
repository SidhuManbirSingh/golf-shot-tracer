"""Local offline FastAPI server for Golf Shot Tracer."""

from __future__ import annotations

import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from tracer import OnnxGolfDetector, load_model_manifest, trace_video

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
OUTPUTS_DIR = BACKEND_DIR / "outputs"
DIST_DIR = PROJECT_ROOT / "dist"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

_detector: OnnxGolfDetector | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _detector
    _detector = OnnxGolfDetector()
    yield
    _detector = None


app = FastAPI(title="Golf Shot Tracer Offline Engine", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    if _detector is None:
        raise HTTPException(status_code=503, detail="Detector not initialized")
    return {
        "status": "ok",
        "engine": "local-gpu",
        "provider": _detector.active_provider,
        "model": Path(_detector.model_path).name,
        "modelVersion": _detector.model_version,
    }


@app.get("/models")
def list_models():
    """Return the versioned model manifest."""
    return load_model_manifest()


@app.post("/models/reload")
def reload_model():
    """Hot-reload the active ONNX model after updating model_manifest.json or swapping the file."""
    global _detector
    _detector = OnnxGolfDetector()
    return {
        "status": "reloaded",
        "model": Path(_detector.model_path).name,
        "modelVersion": _detector.model_version,
        "provider": _detector.active_provider,
    }


@app.post("/trace")
async def trace_endpoint(
    file: UploadFile = File(...),
    tee_x: float | None = Form(None),
    tee_y: float | None = Form(None),
    landing_x: float | None = Form(None),
    landing_y: float | None = Form(None),
    tracer_color: str = Form("#f97316"),
    tracer_style: str = Form("both"),
    handedness: str = Form("right"),
):
    if _detector is None:
        raise HTTPException(status_code=503, detail="Detector not initialized")

    suffix = Path(file.filename or "shot.mp4").suffix or ".mp4"
    job_id = uuid.uuid4().hex[:12]
    out_mp4 = OUTPUTS_DIR / f"{job_id}.mp4"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = tmp.name
        content = await file.read()
        tmp.write(content)

    try:
        tee_norm = (tee_x, tee_y) if (tee_x is not None and tee_y is not None) else None
        landing_norm = (landing_x, landing_y) if (landing_x is not None and landing_y is not None) else None
        result = trace_video(
            tmp_path,
            out_mp4,
            _detector,
            tee_norm=tee_norm,
            landing_norm=landing_norm,
            tracer_color=tracer_color,
            tracer_style=tracer_style,
            handedness=handedness,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {
        "analysis": result["analysis"],
        "tracedVideoUrl": f"/results/{job_id}.mp4",
        "provider": result["provider"],
        "elapsedMs": result["elapsedMs"],
    }


@app.get("/results/{filename}")
def get_result_video(filename: str):
    safe_name = Path(filename).name
    target = OUTPUTS_DIR / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Result video not found")
    return FileResponse(target, media_type="video/mp4", filename=f"golf-shot-traced-{safe_name}")


if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(DIST_DIR), html=True), name="static")
