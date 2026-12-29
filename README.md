# Golf Shot Tracer

A zero-backend, mobile-first **React + TypeScript + Vite** PWA that tracks golf ball trajectories in real time on **iPhone / iOS Safari** and desktop browsers, hosted on GitHub Pages.

## Features (Phase 1 + Phase 2 Ready)
- **Live Rear Camera & Recorded Video Upload:** Uses `getUserMedia({ facingMode: { ideal: 'environment' }, frameRate: { ideal: 60 } })` with `playsinline` for iOS Safari, plus a local video player with `0.25x`/`0.5x`/`1x` playback, frame stepping (`-1f`/`+1f`), and timeline scrubbing.
- **Classical CV Engine (Zero ML required):**
  - Downscaled luminance frame differencing + exponential moving average (EMA) background model + camera-shake guard.
  - Zero-allocation 4-connected blob labeling with area, circularity, early-launch motion-streak allowance, local ring contrast, and tee-zone filtering.
  - 6-state 2D constant-acceleration **Kalman Filter** (`[x, y, vx, vy, ax, ay]`) with gravity prior and coasting across missed frames.
  - **RANSAC** parabolic trajectory fitter + **Hybrid Manual Anchors** (`Tap Impact`, `Tap Landing`, draggable `Apex`) so shots still snap cleanly even when the ball shrinks below 2 px against bright sky.
- **Hybrid ML Mode (ONNX Runtime Web Worker):**
  - Non-blocking Web Worker (`src/ml/onnxWorker.ts`) supporting WebGPU with automatic WASM fallback.
  - Dynamic ROI cropping around the tee zone / Kalman prediction.
  - Auto-supports both YOLOv8/v11 (`[1, 4+C, N]`) and YOLO26 NMS-free (`[1, N, 6]`) `.onnx` exports.
- **Broadcast-Style Shot Tracer & Debug Mode:**
  - Multi-pass glowing arc with tapered width, impact/apex/landing markers, and optional debug overlay (motion mask, accepted/rejected blobs, Kalman gate, velocity vector, and FPS/latency readout).

## Local Development

```bash
npm install
npm test
npm run dev
```

To build for production:

```bash
npm run build
npm run preview
```

## Deploying to GitHub Pages

1. Push this repository to GitHub on the `main` branch.
2. In your GitHub repository, open **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**.
3. Every push to `main` runs `.github/workflows/deploy.yml` (tests → build → deploy).

## iPhone / Mobile Safari Range Tips
- Mount the phone on a **tripod** behind the golfer (down-the-line view) so the background stays static.
- Keep the sun behind or to the side of the camera rather than pointing directly into the lens.
- In Safari, tap **Share → Add to Home Screen** to run full-screen as a PWA.
- If the ball disappears into bright sky mid-flight, tap **Impact** and **Landing** to snap the arc cleanly.

## Loading a Custom or Pretrained `.onnx` Model
1. Export or download `golfball_pretrained.onnx` (or your fine-tuned `golfball_fp16.onnx` / `golfball_int8.onnx` from Google Colab).
2. Either place it at `public/models/golfball.onnx` before building, or open **Settings → Load .onnx Model** in the app to load a `.onnx` file directly from your device.

## Recommended Driving-Range Capture Settings
- **Bay positioning:** Stand near the **edge of a shaded bay** so auto-exposure doesn't meter for dark concrete and clip the overcast sky to pure white (`>= 250`).
- **Exposure / Shutter:** Expose for the sky (tap the sky and drag exposure down slightly) and use **`1/1000s`–`1/2000s`** shutter when available to freeze launch motion blur.
- **Calibration tip:** A bright matte colored ball (e.g., orange/yellow) is helpful for initial camera-angle calibration; standard white golf balls are tracked with the 3-frame achromatic RGB delta + YOLO pipeline.

## Diagnostic Regression CLI
Run the Python diagnostic tool on any `.mp4`/`.mov` clip to inspect audio impact detection (`1–5 kHz`), `%` clipped sky pixels, 8× contrast-boosted `bg - frame` diffs, and per-candidate gate decisions:

```bash
backend\.venv\Scripts\python.exe scripts/diagnose_clip.py path/to/swing.mp4 --handedness right --diff-out tmp_diffs
```
