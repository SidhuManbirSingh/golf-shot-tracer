# Golf Shot Tracer — Native iPhone App (Swift + SwiftUI + CoreML)

This folder packages the complete verified Golf Shot Tracer pipeline into native **iOS Swift** code ready to drop into Xcode on a Mac.

## Files Included
- [ContentView.swift](./ContentView.swift) — Complete SwiftUI iPhone app (`GolfShotTracerApp` entry point, `PhotosPicker`, video player, carry/flight/frames/version badges, Save/Share MP4, and on-device Model Manager sheet).
- [ModelManager.swift](./ModelManager.swift) — Reads `model_manifest.json` (currently `v1.0.0`) and supports **hot-swapping CoreML models on-device** (`Documents/Models/`) without rebuilding the app.
- [CameraStabilizer.swift](./CameraStabilizer.swift) — GPU/ANE translational camera stabilization using Apple `Vision`.
- [ShotAnalyzer.swift](./ShotAnalyzer.swift) — Complete Swift port of the verified offline pipeline:
  - Full-frame `AVAssetReader` decoding (no browser seeking bugs)
  - Auto overcast white-sky contrast adaptation
  - Tee + impact detection with tray-ball persistence filter
  - 2-stage ROI `VNCoreMLRequest` + 3-frame temporal top-hat tracker that **scans all the way to the final frame of the video** (never stops early after carry!)
  - Separate **1st-bounce detector** for accurate carry distance
- [ShotTracerExporter.swift](./ShotTracerExporter.swift) — Burns glowing shot-tracer arc, tracking boxes, `1ST BOUNCE` marker, and carry badge to H.264 MP4 via `AVAssetWriter`.
- [ShotTracerCamera.swift](./ShotTracerCamera.swift) — `AVCaptureSession` configured for 120–240 fps slow-motion capture.
- [BallTrackerCoreML.swift](./BallTrackerCoreML.swift) — Real-time frame-by-frame CoreML + kinematic tracker stub for live camera mode.

## How to Package in Xcode (Mac)
1. Open Xcode → **File → New → Project → iOS App** (SwiftUI, iOS 17+, name: `GolfShotTracer`).
2. Copy all `.swift` files from this `ios/` folder into the Xcode target (replacing the generated `App` and `ContentView.swift`).
3. Copy `../public/models/model_manifest.json` into the Xcode target (make sure **Add to target** is checked).
4. Bundle your CoreML model as `GolfBallDetector.mlmodelc` (or `.mlpackage`, which Xcode compiles automatically to `.mlmodelc`).
   - *Note:* During Phase 2 Colab export, `yolo26n` hit a `coremltools 9.0` MIL op 282 error (`only 0-dimensional arrays can be converted to Python scalars`). On macOS, either convert with an updated `coremltools`/`ultralytics`, or export a fine-tuned `yolov8n` with:
     ```bash
     yolo export model=best.pt format=coreml imgsz=640 nms=True half=True
     ```
5. In `Info.plist`, add:
   - `NSCameraUsageDescription`: `"Record golf swings at 120-240 fps to trace ball flight."`
   - `NSPhotoLibraryAddUsageDescription`: `"Save traced golf shot videos to your Photos library."`
6. Build & run on your iPhone!

## How to Swap / Update the Model Later (v1.0.0 → v1.1.0+)
- **Offline Windows App:** Replace `public/models/golfball.onnx`, bump `"version"` in `public/models/model_manifest.json`, and call `POST http://127.0.0.1:8000/models/reload` (or restart `start-offline.bat`). You can also set the `GOLF_MODEL_PATH` environment variable to point at any `.onnx` file.
- **iPhone App (no rebuild needed):** Tap the **v1.0.0** chip in the top-right toolbar → enter the new version label → tap **Import .mlpackage / .mlmodelc**. Tap **Reset to Bundled v1.0.0** anytime to revert.
