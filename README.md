<p align="center">
  <img src="./public/icon.svg" alt="Golf Shot Tracer Icon" width="76" height="76" />
</p>

<h1 align="center">Golf Shot Tracer</h1>

> **Live, real-time golf ball shot-tracer** — React + TypeScript PWA hosted on GitHub Pages, running on iPhone 18 Pro via mobile Safari *or* desktop browsers.
>
> **Includes** a local GPU-accelerated Python/ONNX backend (DirectML) served over FastAPI at `http://127.0.0.1:8000`, plus an in-browser ONNX Runtime Web Worker with automatic WebGPU → WASM fallback.

<p align="center">
  <img src="./docs/demo.gif" alt="Golf Shot Tracer Demo — Real Night Range Shot Trace" width="320" />
</p>

<br>

![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-deployed-2ea44f?style=for-the-badge)
![TypeScript](https://img.shields.io/badge/TypeScript-react-3178C6?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?style=for-the-badge)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-web-4F46E5?style=for-the-badge)
![vitest](https://img.shields.io/badge/vitest-tests-6E40AA?style=for-the-badge)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)

<br>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Architecture Diagram](#architecture-diagram-mermaid)
- [Tech Stack & Tools Used](#tech-stack--tools-used)
- [Directory Layout](#directory-layout)
- [Features](#features)
- [Quick Start — Local Development](#quick-start--local-development)
  - [Installation](#installation)
  - [Run dev server](#run-dev-server)
  - [Run unit tests](#run-unit-tests)
  - [Production build & preview](#production-build--preview)
- [Running the Local GPU Backend](#running-the-local-gpu-backend)
- [Deploying to GitHub Pages](#deploying-to-github-pages)
- [Using the Web App](#using-the-web-app)
  - [Live Camera](#live-camera)
  - [Upload Video](#upload-video)
  - [HUD & Settings (Turn Off Camera toggle, Handedness selector)](#hud--settings-turn-off-camera-toggle-handedness-selector)
  - [Loading a Custom `.onnx` Model](#loading-a-custom-onnx-model)
  - [Diagnosing a Clip](#diagnosing-a-clip)
- [Capture & Recording Guidelines](#capture--recording-guidelines)
- [Known Results & Verified Diagnostics](#known-results--verified-diagnostics)
- [Roadmap / Next Steps](#roadmap--next-steps)
- [License](#license)

---

## Architecture Diagram (Mermaid)

<details>
<summary>Click to expand architecture diagram</summary>

```mermaid
flowchart TD
    subgraph UI ["Web Frontend (React + TS + Vite)"]
        A[App.tsx — Shell]:::ui
        B[Hud.tsx — Camera / Record / Upload]:::ui
        C[onnxWorker.ts — Web Worker ONNX]:::ui
        D[shotAnalyzer.ts — 3-frame RGB delta + audio]:::ui
        E[frameExtractor.ts — requestVideoFrameCallback / seek]:::ui
    end

    subgraph BE ["Python Backend (FastAPI + DirectML)"]
        F[tracer.py — main pipeline]:::be
        G[server.py — /health / /trace / /results]:::be
        H[cv2 + numpy + scipy + opencv + onnxruntime-directml]:::be
    end

    subgraph ML ["ML / Detection Layer"]
        I[golfball.onnx — YOLO26n NMS-free]:::ml
        J[DirectML / CPU fallback]:::ml
    end

    subgraph CLI ["Diagnostics CLI"]
        K[diagnose_clip.py — per-clip analysis]:::cli
    end

    A -- "video / frames" --> E -- "CSI / file" --> F
    B -- "video / upload" --> F
    C -- "tensor / inference" --> J
    D -- "3-frame diff + audio RMS" --> F
    F -- "traced MP4 + JSON analysis" --> G
    G -- "serves dist/ UI + /health + /trace" --> A
    G -- "returns analysis JSON + /results/<mp4>" --> A
    K -- "per-clip status / t0 / gates" --> G
```

<style>
  .ui   { fill:#6366f1; }
  .be   { fill:#059669; }
  .ml   { fill:#a855f7; }
  .cli  { fill:#d946ef; }
</style>
</details>

---

## Tech Stack & Tools Used

| Layer | Tech / Package | Purpose |
|-------|----------------|---------|
| **Frontend** | React 19, TypeScript, Vite 6 | SPA / PWA build |
| | Tailwind-free CSS (custom `src/styles.css`) | Light `080c12` theme |
| | `onnxruntime-web` `^1.21.0` | Browser ONNX inference (WebGPU auto-fallback → WASM) |
| | `vite-plugin-react` | React Fast Refresh |
| | `vitest` `^3.0.7` | Unit tests (14 currently) |
| | `firecrawl_search` / `firecrawl_scrape` | External research (historical / competitor) |
| **Backend** | FastAPI `^0.115.0` | HTTP server (`/health`, `/trace`, `/results`, `/models`) |
| | `uvicorn[standard]` `^0.32.0` | ASGI runner |
| | `onnxruntime-directml` `^1.19.0` | DirectML GPU inference on Windows |
| | `opencv-python` `^4.10.0` | Video I/O, stabilization, frame extraction |
| | `numpy` `^1.26.0` | Numerical ops, median background, RGB delta |
| | `scipy` `^1.13.0` | 1–5 kHz bandpass audio impact detector |
| | `imageio-ffmpeg` `^0.5.1` | ffmpeg binary path for ffmpeg calls |
| **ML / Detection** | `golfball.onnx` — YOLO26n NMS-free (50 epochs on `anna-gaming/golfball`) | Ball detection |
| | 3-frame achromatic white RGB delta (`0.60*min(ΔR,ΔG,ΔB) + 0.40*gray_delta`) | Suppresses vivid yellow/green clutter |
| | Dual-polarity backlit diff (`bg - frame` / `abs(bg - frame)`) near bright sky (`>= 160`) | Overcast / bright-sky robustness |
| | Kalman Filter 6-state (`[x, y, vx, vy, ax, ay]`) with gravity prior | Smooths across missed frames |
| | RANSAC parabolic trajectory fitter + hybrid manual anchors (`Tap Impact`, `Tap Landing`, draggable `Apex`) | Clean arcs even when ball shrinks < 2 px |
| **CLI / Diagnostics** | `scripts/diagnose_clip.py` | Per-clip status, `t0`, `impactSource`, sky clipped %, gate decisions |
| **CI / Deploy** | GitHub Actions `.github/workflows/deploy.yml` | `npm test` → `npm run build` → upload `dist/` → GitHub Pages |

---

## Directory Layout

```
golf-shot-tracer/
├─ .github/
│   └─ workflows/
│      ├─ build-ipa.yml    (iOS build pipeline)
│      └─ deploy.yml       (GitHub Pages CI)
├─ ios/                    (Swift / CoreML app — paused iOS edits)
│   └─ ...Swift source files...
├─ backend/
│   ├─ requirements.txt
│   ├─ server.py           (FastAPI + /health / /trace)
│   └─ tracer.py           (main pipeline, evaluate_candidate_track, detect_audio_impact)
│   └─ .venv/             (Python env: cv2, numpy, scipy, onnxruntime-directml, fastapi, uvicorn)
├─ public/
│   ├─ config/
│   │   └─ tracking_gates.json   (shared thresholds: launchAngleDeg 6–89, maxWrongDirectionNorm 0.14, zig-zag, etc.)
│   ├─ models/
│   │   ├─ golfball.onnx       (ONNX model)
│   │   └─ model_manifest.json (version + metrics)
│   ├─ icon.svg            (used by manifest.webmanifest + Vite)
│   ├─ manifest.webmanifest (PWA manifest, references public/icon.svg)
│   └─ ort/                (ORT WASM assets, auto-copied by scripts/copy-ort-wasm.mjs)
├─ scripts/
│   ├─ copy-ort-wasm.mjs
│   ├─ diagnose_clip.py    (CLI diagnostic runner)
│   ├─ export_coreml.py
│   └─ local_cv_harness.py
├─ src/
│   ├─ App.tsx             (main shell, deactivateCamera, localStorage tee anchor)
│   ├─ components/
│   │   ├─ Hud.tsx          (Camera On/Off toggle, handedness, Settings modal)
│   │   └─ VideoControls.tsx
│   ├─ cv/
│   │   ├─ __tests__/tracker.test.ts   (14 Vitest tests — all passing)
│   │   ├─ audioImpact.ts         (Web Audio 1–5 kHz RMS spike detector)
│   │   ├─ blobFilter.ts
│   │   ├─ frameExtractor.ts      (requestVideoFrameCallback + seek fallback)
│   │   ├─ kalmanFilter.ts        (6-state KF)
│   │   ├─ motionDetector.ts
│   │   ├─ shotAnalyzer.ts        (3-frame RGB delta, dual-polarity diff, reject-and-continue loop)
│   │   ├─ stabilizer.ts          (4-DOF RANSAC Lucas-Kanade)
│   │   ├─ trackGates.ts          (evaluate_candidate_track, launch-angle, handedness, zig-zag, slow-start)
│   │   ├─ trajectoryFitter.ts
│   │   └─ types.ts               (Handedness, ImpactSource, FailureReason, status, etc.)
│   ├─ ml/
│   │   ├─ onnxWorker.ts          (Web Worker ONNX + dispose())
│   │   └─ localBackendClient.ts  (FastAPI client, forwards handedness)
│   ├─ input/
│   │   ├─ cameraSource.ts
│   │   └─ videoFileSource.ts
│   └─ render/
│       ├─ debugRenderer.ts
│       ├─ tracerRenderer.ts
│       └─ videoExporter.ts
├─ package.json            (npm scripts: dev, build, preview, test, postinstall)
├─ vite.config.ts        (Vite config base: './')
├─ tsconfig.app.json     (TypeScript app config)
├─ README.md             ← this file
└─ start-offline.bat     (launch local backend + open browser)
```

---

## Features

| Feature | Description |
|---------|-------------|
| **Live Rear Camera** | `getUserMedia({facingMode:{ideal:'environment'}, frameRate:{ideal:60}})` — iOS Safari playsinline + `0.25x`/`0.5x`/`1x` playback, frame stepping (`-1f`/`+1f`), timeline scrubbing. |
| **Upload Video** | Drop any `.mp4`/`.mov` → FastAPI `/trace` → returned traced MP4 + JSON analysis. |
| **Classical CV Engine (Zero ML required)** | Downscaled luminance frame differencing + EMA background model + camera-shake guard. 4-connected blob labeling with area, circularity, early-launch motion-streak allowance, local ring contrast, tee-zone filtering. 6-state Kalman Filter + RANSAC parabolic trajectory fitter + Hybrid Manual Anchors. |
| **Hybrid ML Mode (ONNX Runtime Web Worker)** | Non-blocking Web Worker (`onnxWorker.ts`) — WebGPU auto-fallback → `onnxruntime-web` WASM. Supports YOLOv8/v11 (`[1,4+C,N]`) and YOLO26 NMS-free (`[1,N,6]`). Dynamic ROI cropping around tee zone / Kalman prediction. |
| **Broadcast-Style Shot Tracer & Debug Mode** | Multi-pass glowing arc (tapered width), impact / apex / landing markers, optional debug overlay (motion mask, accepted/rejected blobs, Kalman gate, velocity vector, FPS/latency readout). |
| **Handedness Toggle** | `right` / `left` selector in HUD Settings, forwarded to `/trace` and Python `evaluate_candidate_track`. |
| **Turn Off Camera** / **Live Camera** toggle | `deactivateCamera()` → clean return to upload mode; persists tee anchor via `localStorage` key `golf_shot_tracer_tee_anchor`. |
| **Honest `no_ball_detected` State** | Never fabricates a `Carry: ~18m` arc; explicitly shows `"No ball detected"` with cause (`filtered_backswing`, `sky_overexposed`, `no_audio_impact`, `low_contrast`). |
| **CLI Diagnostic Runner** | `scripts/diagnose_clip.py` — outputs audio impact (`1–5 kHz`), `%` clipped sky pixels, 8× contrast-boosted `bg - frame` diffs, per-candidate gate decisions, traced MP4 output. |
| **GitHub Pages CI** | `npm test` → `npm run build` → GitHub Actions → deploy to `github.io`. |
| **Custom `.onnx` Model Loading** | Place `golfball.onnx` at `public/models/` before build, or use **Settings → Load .onnx Model** in the app to load from device. |

---

## Quick Start — Local Development

### Installation

```bash
# 1️⃣ Clone / cd into the repo
git clone https://github.com/SidhuManbirSingh/golf-shot-tracer.git
cd golf-shot-tracer

# 2️⃣ Install deps (npm)
npm install        # installs deps + runs scripts/copy-ort-wasm.mjs → copies ORT WASM to public/ort/

# 3️⃣ (Optional) Create the Python backend venv
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt   # fastapi, uvicorn, opencv-python, numpy, scipy, onnxruntime-directml, imageio-ffmpeg
cd ..   # back to repo root
```

### Run dev server

```bash
npm run dev          # Vite dev server at http://localhost:5173
```

In another terminal, start the GPU backend:

```bash
cd backend
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
# Verify: curl -sS http://127.0.0.1:8000/health  →  {"status":"ok",...}
```

Open `http://127.0.0.1:8000` — the Vite dev proxy will serve the UI, and all `/trace` calls go to the local backend.

### Run unit tests

```bash
npm test             # vitest run — 14 passed (14)
```

### Production build & preview

```bash
npm run build        # node scripts/copy-ort-wasm.mjs && tsc -b && vite build
npm run preview      # serves dist/ at http://localhost:4173 (mimics GitHub Pages)
```

---

## Running the Local GPU Backend

```bash
cd E:\golf-shot-tracer\backend
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Verify:

```bash
curl -sS http://127.0.0.1:8000/health
# → {"status":"ok","engine":"local-gpu","provider":"DmlExecutionProvider","model":"golfball.onnx","modelVersion":"1.0.0"}
```

The `/trace` endpoint accepts `POST` with `file`, `tee_x / tee_y`, `landing_x / landing_y`, `tracer_color`, `tracer_style`, `handedness`.

---

## Deploying to GitHub Pages

The repo already includes `.github/workflows/deploy.yml`. On every push to `main`:

1. `npm ci`
2. `npm test` → **14 passed** (vitest)
3. `npm run build` → `dist/` rebuilt (Vite + TypeScript)
4. Upload `dist/` artifact
5. Deploy to `github-pages`

GitHub Pages hosts the **static frontend (`dist/`)** with zero backend required. The local FastAPI server is only for optional Windows DirectML GPU acceleration during desktop testing.

---

## Using the Web App

### Live Camera

1. Mount the phone on a **tripod** behind the golfer (down-the-line view). Keep the background static.
2. Tap **Start Camera** — the feed appears. The tracker begins analyzing immediately.
3. Tap **Impact** when the ball leaves the tee.
4. Tap **Landing** (or let the arc auto-stop at the video end).
5. The glowing orange arc renders with markers.

### Upload Video

1. Click **Upload Video** and select any `.mp4`/`.mov` file.
2. The backend processes it (same pipeline as live camera) and returns:
   - A **traced MP4** (glowing arc + markers)
   - **JSON analysis** (`status`, `impactSource`, `skyClippedPct`, `trackedCount`, `flightTimeSec`, `estCarryMeters`, `failureReason` if any)
3. Download the MP4 and review the JSON.

### HUD & Settings

- **Turn Off Camera** — switches back to upload mode cleanly.
- **Handedness** — select `right` or `left`; gates adjust accordingly.
- **Tee anchor** — saved in `localStorage` (`golf_shot_tracer_tee_anchor`) across sessions.

### Loading a Custom `.onnx` Model

1. Export or download your `.onnx` (e.g., from Google Colab).
2. Either:
   - Place it at `public/models/golfball.onnx` **before** running `npm run build`, OR
   - Open **Settings → Load .onnx Model** in the app and select the file from your device.

### Diagnosing a Clip

Run the Python diagnostic on any video:

```bash
# From the repo root (Windows PowerShell)
backend\.venv\Scripts\python.exe scripts\diagnose_clip.py path/to/swing.mp4 --handedness right --diff-out tmp_diffs
```

Output includes:

- `status`: `"tracked"` / `"no_ball_detected"`
- `impactSource`: `"audio"` / `"motion_fallback"`
- `audioImpactSec`, `audioConfidence`
- `skyClippedPct`: % of sky pixels >= 250
- Per-candidate `launchAngleDeg`, `outwardDisp`, `rejectReason`
- Traced MP4 written to `temp/` (or `--diff-out` directory)

---

## Capture & Recording Guidelines

| Condition | Recommendation |
|-----------|----------------|
| **Overcast / shaded bay** | Stand near the **edge of a shaded bay** so AE doesn't meter for dark concrete and clip the sky (`>= 250`). Expose for the sky (tap sky, drag exposure down). Use `1/1000s`–`1/2000s` shutter if available. |
| **Sunny blue sky** | Same AE precautions; a bright matte ball (orange/yellow) helps initial calibration. |
| **Golden hour / backlit** | Expose for the sky; the ball may flare — the 3-frame achromatic delta handles this best. |
| **Night range / floodlights** | Auto-exposure may clip bright floodlights; same `>= 250` rule applies. Use the diagnostic CLI to verify `skyClippedPct`. |
| **Frame rate** | **Minimum 30 fps**; **60 fps** preferred (ball moves less per frame, cleaner RGB delta). |
| **Shutter** | Fast shutter (`1/1000s`–`1/2000s`) freezes launch motion blur. |
| **Practice swings** | Record **20–30 practice swings** as negative examples; the reject-and-continue loop + anti-backswing gates will ignore them. |
| **Balls** | Standard white golf balls are tracked with the 3-frame achromatic RGB delta + YOLO. Matte colored balls (orange/yellow) help with initial camera-angle calibration. |

---

## Known Results & Verified Diagnostics

### CLI Diagnostics (`scripts/diagnose_clip.py`, `DmlExecutionProvider`)

| Clip | `status` | `trackedCount` | `flightTimeSec` | `estCarryMeters` | `impactSource` | `failureReason` |
|------|----------|----------------|-----------------|------------------|----------------|-----------------|
| **`IMG_0015.MP4`** (night driving range, 30 fps) | `tracked` | **32** | **1.03** | **43** | `"audio"` (`t=3.03s` mat tap, real strike `t=6.533s`) | `null` |
| **`IMG_0011.MP4`** (dead-center down-the-line, night) | `tracked` | **5** | **0.57** | **20** | `"audio"` (`t=2.5875s`) | `null` |
| **Overcast clip** (`media_1798541299487_fe560d7b.mp4`, 6.50s, 1920×1080, 30 fps) | `no_ball_detected` | **0** | — | — | `"motion_fallback"` | `"filtered_backswing"` (6 backswing/clubhead candidates rejected) |

### Unit Tests (`npm.cmd test`)

```
✓ src/cv/__tests__/tracker.test.ts (14 tests) 13ms
Test Files  1 passed (1)
Tests  14 passed (14)
```

### Build (`npm.cmd run build`)

```
✓ copy-ort-wasm ... Copied 8 ONNX Runtime WASM assets.
vite v6.4.6 building for production...
✓ 43 modules transformed.
✓ built in 2.04s
```

### Git Commits Pushed to `origin main`

| Commit | Message |
|--------|---------|
| `3c4bb51` | feat(core): add shared tracking_gates config, Web Audio impact detector, and pure anti-clubhead track gates |
| `f9719cb` | feat(web): add Camera On/Off toggle, native-res ROI crops, tensor disposal, audio impact & honest no-ball state |
| `8587af6` | feat(python): add 3-frame achromatic RGB delta, audio impact detection, anti-clubhead gates, and diagnose_clip CLI |
| `68bb865` | fix(tracking): allow straight down-the-line shots while rejecting backswing zig-zags |
| `17c0333` | test(web): add anti-clubhead/backswing gate tests and update README capture & diagnostics docs |
| `1eb9442` | chore(web): clean unused import and add yieldToPaint helper in shotAnalyzer |

### Local GPU Backend

Start with `start-offline.bat` or:

```bash
cd E:\golf-shot-tracer\backend
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Verify with `curl -sS http://127.0.0.1:8000/health` → `200 OK` (`{"status":"ok","engine":"local-gpu","provider":"DmlExecutionProvider",...}`).

---

## Roadmap / Next Steps

| Priority | Item |
|----------|------|
| **High** | Resume native iOS Swift / CoreML port (requires macOS VM or Mac; currently paused per user request). |
| **High** | Fine-tune `golfball.onnx` with pseudo-labeled course footage (run `diagnose_clip.py` → review montages → export `640×640` cropped tiles → fine-tune YOLO26n). |
| **Medium** | Add `export_coreml.py` to generate `.mlmodelc` from the ONNX model for iOS deployment. |
| **Medium** | Expand `tracking_gates.json` with per-condition `launchAngleDeg` ranges (sunny vs. overcast vs. night). |
| **Low** | Add side‑camera (down-the-line + face‑on) mode for 3‑D carry estimation. |
| **Low** | Auto-GitHub-Pages deploy from within the Vite `preview` lifecycle (push on `npm run preview` success). |

---

## License

MIT License. See the repo `LICENSE` file for full terms.

---

*Built with ❤️ for golfers who want broadcast‑quality video analysis without leaving their phone or laptop.*