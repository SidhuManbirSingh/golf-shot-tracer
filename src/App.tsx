import { useCallback, useEffect, useRef, useState } from 'react';
import { Hud, type AnchorEditMode, type InputSourceKind } from './components/Hud.tsx';
import { VideoControls } from './components/VideoControls.tsx';
import { ShotTrackerPipeline } from './cv/trackerPipeline.ts';
import type { HudMetrics, ManualAnchors, TrackerConfig } from './cv/types.ts';
import { startRearCamera, type CameraSession } from './input/cameraSource.ts';
import { loadVideoFile, type VideoFileSession } from './input/videoFileSource.ts';
import { MlDetectorClient } from './ml/mlDetectorClient.ts';
import { renderDebugOverlay } from './render/debugRenderer.ts';
import {
  canvasToNorm,
  computeVideoDisplayRect,
  normToCanvas,
  renderShotTracer,
} from './render/tracerRenderer.ts';

const DEFAULT_CONFIG: TrackerConfig = {
  sensitivity: 55,
  minBallLuminance: 165,
  processWidth: 480,
  mode: 'classical',
  tracerColor: '#f97316',
};

export function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const procCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const pipelineRef = useRef<ShotTrackerPipeline>(new ShotTrackerPipeline());
  const mlClientRef = useRef<MlDetectorClient | null>(null);
  const cameraRef = useRef<CameraSession | null>(null);
  const videoFileRef = useRef<VideoFileSession | null>(null);

  const [sourceKind, setSourceKind] = useState<InputSourceKind>('camera');
  const [config, setConfig] = useState<TrackerConfig>(DEFAULT_CONFIG);
  const configRef = useRef<TrackerConfig>(DEFAULT_CONFIG);

  const [debugEnabled, setDebugEnabled] = useState(false);
  const debugEnabledRef = useRef(false);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [anchorEditMode, setAnchorEditMode] = useState<AnchorEditMode>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);

  // Video playback state
  const [isPlaying, setIsPlaying] = useState(false);
  const [videoTime, setVideoTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1);

  const [metrics, setMetrics] = useState<HudMetrics>({
    fps: 0,
    cvMs: 0,
    mlMs: 0,
    trackerState: 'IDLE',
    observationCount: 0,
    inlierRatio: 0,
    cameraShake: false,
    mlStatus: 'idle',
    mlBackend: 'none',
  });

  // Sync refs for zero-rerender 60fps loop
  useEffect(() => {
    configRef.current = config;
  }, [config]);

  useEffect(() => {
    debugEnabledRef.current = debugEnabled;
  }, [debugEnabled]);

  // Initialize ML Worker client
  useEffect(() => {
    const client = new MlDetectorClient((mlStatus, mlBackend) => {
      setMetrics((prev) => ({ ...prev, mlStatus, mlBackend }));
    });
    mlClientRef.current = client;
    return () => {
      client.dispose();
    };
  }, []);

  // Auto-load default ./models/golfball.onnx when Hybrid ML mode is selected
  useEffect(() => {
    const client = mlClientRef.current;
    if (config.mode === 'hybrid-ml' && client && client.getStatus() === 'idle') {
      // Resolve against the page (not the worker's /assets/ path) so it works on any github.io subpath
      client.loadFromUrl(new URL('./models/golfball.onnx', document.baseURI).href);
    }
  }, [config.mode]);

  // Camera lifecycle
  const activateCamera = useCallback(async () => {
    videoFileRef.current?.dispose();
    videoFileRef.current = null;
    cameraRef.current?.stop();
    cameraRef.current = null;
    setCameraError(null);

    const video = videoRef.current;
    if (!video) return;

    try {
      const session = await startRearCamera(video);
      cameraRef.current = session;
      setSourceKind('camera');
      pipelineRef.current.arm();
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? err.message
          : 'Unable to access rear camera. You can still upload a swing video.'
      );
    }
  }, []);

  useEffect(() => {
    void activateCamera();
    return () => {
      cameraRef.current?.stop();
      videoFileRef.current?.dispose();
    };
  }, [activateCamera]);

  const handleSelectSource = (kind: InputSourceKind) => {
    if (kind === 'camera') {
      void activateCamera();
    }
  };

  const handleUploadVideo = async (file: File) => {
    const video = videoRef.current;
    if (!video) return;

    cameraRef.current?.stop();
    cameraRef.current = null;
    videoFileRef.current?.dispose();
    setCameraError(null);

    try {
      const session = await loadVideoFile(video, file);
      videoFileRef.current = session;
      setSourceKind('video');
      setVideoDuration(video.duration || 0);
      setVideoTime(0);
      video.playbackRate = playbackRate;
      await video.play();
      setIsPlaying(true);
      pipelineRef.current.arm();
    } catch (err) {
      setCameraError(err instanceof Error ? err.message : 'Failed to load video.');
    }
  };

  const handleUploadOnnx = async (file: File) => {
    if (!mlClientRef.current) return;
    await mlClientRef.current.loadFromFile(file);
    setConfig((prev) => ({ ...prev, mode: 'hybrid-ml' }));
  };

  // Main 60fps CV + Render loop (runs outside React state)
  useEffect(() => {
    let rafId = 0;
    let rvfcId = 0;
    let disposed = false;

    let frameCounter = 0;
    let lastFpsStamp = performance.now();
    let smoothedFps = 0;
    let lastHudUpdate = 0;
    let lastCvMs = 0;
    let lastDebugSnap: ReturnType<ShotTrackerPipeline['processFrame']>['debug'] | null = null;

    const processAndRender = (nowMs: number) => {
      if (disposed) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas) return;

      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const targetW = Math.round(canvas.clientWidth * dpr);
      const targetH = Math.round(canvas.clientHeight * dpr);
      if (targetW > 0 && targetH > 0 && (canvas.width !== targetW || canvas.height !== targetH)) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (vw > 0 && vh > 0) {
        const rect = computeVideoDisplayRect(canvas.width, canvas.height, vw, vh);

        // Process frame when video has new visual data
        if (video.readyState >= 2) {
          if (!procCanvasRef.current) {
            procCanvasRef.current = document.createElement('canvas');
          }
          const procCanvas = procCanvasRef.current;
          const procW = configRef.current.processWidth;
          const procH = Math.max(120, Math.round((vh / vw) * procW));
          if (procCanvas.width !== procW || procCanvas.height !== procH) {
            procCanvas.width = procW;
            procCanvas.height = procH;
          }

          const pCtx = procCanvas.getContext('2d', { willReadFrequently: true });
          if (pCtx) {
            const tCvStart = performance.now();
            pCtx.drawImage(video, 0, 0, procW, procH);
            const imgData = pCtx.getImageData(0, 0, procW, procH);

            const mlClient = mlClientRef.current;
            const mlDets =
              configRef.current.mode === 'hybrid-ml' && mlClient?.getStatus() === 'ready'
                ? mlClient.getLatestDetections()
                : [];

            const stepOut = pipelineRef.current.processFrame(
              imgData.data,
              procW,
              procH,
              nowMs / 1000,
              configRef.current,
              mlDets
            );
            lastCvMs = performance.now() - tCvStart;
            lastDebugSnap = stepOut.debug;

            if (
              configRef.current.mode === 'hybrid-ml' &&
              mlClient?.getStatus() === 'ready' &&
              stepOut.recommendedRoi
            ) {
              mlClient.submitFrame(imgData.data, procW, procH, stepOut.recommendedRoi);
            }
          }
        }

        // Render shot tracer + anchors
        const curve = pipelineRef.current.getCurve();
        const anchors = pipelineRef.current.getAnchors();
        renderShotTracer(ctx, rect, curve, anchors, configRef.current.tracerColor, 1);

        if (debugEnabledRef.current) {
          renderDebugOverlay(ctx, rect, lastDebugSnap);
        }
      }

      // FPS & throttled HUD updates (~6 Hz)
      frameCounter++;
      const elapsed = nowMs - lastFpsStamp;
      if (elapsed >= 400) {
        smoothedFps = (frameCounter * 1000) / elapsed;
        frameCounter = 0;
        lastFpsStamp = nowMs;
      }

      if (nowMs - lastHudUpdate >= 160) {
        lastHudUpdate = nowMs;
        const curve = pipelineRef.current.getCurve();
        const mlClient = mlClientRef.current;
        setMetrics((prev) => ({
          ...prev,
          fps: smoothedFps,
          cvMs: lastCvMs,
          mlMs: mlClient?.getLastInferMs() ?? 0,
          trackerState: pipelineRef.current.getState(),
          observationCount: lastDebugSnap?.observationCount ?? 0,
          inlierRatio: curve?.inlierRatio ?? 0,
          cameraShake: lastDebugSnap?.cameraShake ?? false,
        }));
        if (videoRef.current && !videoRef.current.paused) {
          setVideoTime(videoRef.current.currentTime);
        }
      }
    };

    const scheduleNext = () => {
      if (disposed) return;
      const video = videoRef.current as (HTMLVideoElement & {
        requestVideoFrameCallback?: (cb: (now: number) => void) => number;
      }) | null;

      if (video && typeof video.requestVideoFrameCallback === 'function') {
        rvfcId = video.requestVideoFrameCallback(() => {
          processAndRender(performance.now());
          scheduleNext();
        });
      } else {
        rafId = requestAnimationFrame((now) => {
          processAndRender(now);
          scheduleNext();
        });
      }
    };

    // Also keep a background rAF for paused video anchor edits
    const fallbackTick = () => {
      if (disposed) return;
      if (videoRef.current?.paused) {
        processAndRender(performance.now());
      }
      rafId = requestAnimationFrame(fallbackTick);
    };

    scheduleNext();
    rafId = requestAnimationFrame(fallbackTick);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      const video = videoRef.current as (HTMLVideoElement & {
        cancelVideoFrameCallback?: (id: number) => void;
      }) | null;
      if (video && typeof video.cancelVideoFrameCallback === 'function' && rvfcId) {
        video.cancelVideoFrameCallback(rvfcId);
      }
    };
  }, []);

  // Pointer tap / drag for manual anchors
  const draggingAnchorRef = useRef<keyof ManualAnchors | null>(null);

  const getNormFromPointer = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return null;
    const b = canvas.getBoundingClientRect();
    const dpr = canvas.width / Math.max(1, b.width);
    const cx = (e.clientX - b.left) * dpr;
    const cy = (e.clientY - b.top) * dpr;
    const rect = computeVideoDisplayRect(
      canvas.width,
      canvas.height,
      video.videoWidth || canvas.width,
      video.videoHeight || canvas.height
    );
    return { norm: canvasToNorm(cx, cy, rect), cx, cy, rect };
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const hit = getNormFromPointer(e);
    if (!hit || !hit.norm) return;

    if (anchorEditMode) {
      pipelineRef.current.setAnchor(anchorEditMode, hit.norm);
      draggingAnchorRef.current = anchorEditMode;
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    // Check if user grabbed an existing anchor handle
    const anchors = pipelineRef.current.getAnchors();
    for (const key of ['impact', 'apex', 'landing'] as const) {
      const pt = anchors[key];
      if (!pt) continue;
      const px = normToCanvas(pt, hit.rect);
      if (Math.hypot(px.x - hit.cx, px.y - hit.cy) <= 28) {
        draggingAnchorRef.current = key;
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
    }
  };

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!draggingAnchorRef.current) return;
    const hit = getNormFromPointer(e);
    if (!hit || !hit.norm) return;
    pipelineRef.current.setAnchor(draggingAnchorRef.current, hit.norm);
  };

  const handleCanvasPointerUp = () => {
    if (draggingAnchorRef.current && anchorEditMode) {
      setAnchorEditMode(null);
    }
    draggingAnchorRef.current = null;
  };

  // Video transport actions
  const handleTogglePlay = async () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      await v.play();
      setIsPlaying(true);
    } else {
      v.pause();
      setIsPlaying(false);
    }
  };

  const handleStepFrame = (delta: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.pause();
    setIsPlaying(false);
    const next = Math.max(0, Math.min(v.duration || 0, v.currentTime + delta / 60));
    v.currentTime = next;
    setVideoTime(next);
  };

  const handleSeek = (t: number) => {
    const v = videoRef.current;
    if (!v) return;
    v.currentTime = t;
    setVideoTime(t);
  };

  const handleCycleSpeed = () => {
    const speeds = [1, 0.5, 0.25];
    const next = speeds[(speeds.indexOf(playbackRate) + 1) % speeds.length];
    setPlaybackRate(next);
    if (videoRef.current) {
      videoRef.current.playbackRate = next;
    }
  };

  const handleArmOrReset = () => {
    const state = pipelineRef.current.getState();
    if (state === 'IDLE' || state === 'COMPLETE') {
      pipelineRef.current.arm();
    } else {
      pipelineRef.current.reset();
    }
  };

  return (
    <main className="stage">
      <video ref={videoRef} className="video-layer" playsInline muted autoPlay />
      <canvas
        ref={canvasRef}
        className="canvas-layer"
        onPointerDown={handleCanvasPointerDown}
        onPointerMove={handleCanvasPointerMove}
        onPointerUp={handleCanvasPointerUp}
      />

      {sourceKind === 'video' && (
        <VideoControls
          isPlaying={isPlaying}
          currentTime={videoTime}
          duration={videoDuration}
          playbackRate={playbackRate}
          onTogglePlay={() => void handleTogglePlay()}
          onStepFrame={handleStepFrame}
          onSeek={handleSeek}
          onCycleSpeed={handleCycleSpeed}
        />
      )}

      <Hud
        sourceKind={sourceKind}
        onSelectSource={handleSelectSource}
        onUploadVideo={(f) => void handleUploadVideo(f)}
        onUploadOnnx={(f) => void handleUploadOnnx(f)}
        config={config}
        onUpdateConfig={(patch) => setConfig((prev) => ({ ...prev, ...patch }))}
        metrics={metrics}
        debugEnabled={debugEnabled}
        onToggleDebug={() => setDebugEnabled((d) => !d)}
        settingsOpen={settingsOpen}
        onToggleSettings={() => setSettingsOpen((s) => !s)}
        anchorEditMode={anchorEditMode}
        onSetAnchorEditMode={setAnchorEditMode}
        onClearAnchors={() => pipelineRef.current.clearAnchors()}
        onArmOrReset={handleArmOrReset}
        cameraError={cameraError}
      />
    </main>
  );
}

export default App;
