import { useCallback, useEffect, useRef, useState } from 'react';
import { Hud, type AnchorEditMode, type InputSourceKind } from './components/Hud.tsx';
import { VideoControls } from './components/VideoControls.tsx';
import { analyzeRecordedShot, validateClipDuration } from './cv/shotAnalyzer.ts';
import { fitShotTrajectory } from './cv/trajectoryFitter.ts';
import type {
  ManualAnchors,
  ShotAnalysisResult,
  TrackerConfig,
  TrajectoryCurve,
} from './cv/types.ts';
import { startRearCamera, type CameraSession } from './input/cameraSource.ts';
import { loadVideoFile, type VideoFileSession } from './input/videoFileSource.ts';
import {
  checkLocalBackend,
  traceWithLocalBackend,
  type LocalBackendStatus,
} from './ml/localBackendClient.ts';
import { MlDetectorClient } from './ml/mlDetectorClient.ts';
import {
  canvasToNorm,
  computeVideoDisplayRect,
  normToCanvas,
  renderAnalyzedShot,
  renderShotTracer,
} from './render/tracerRenderer.ts';
import { exportTracedVideo } from './render/videoExporter.ts';

const DEFAULT_CONFIG: TrackerConfig = {
  sensitivity: 60,
  minBallLuminance: 150,
  processWidth: 340,
  mode: 'hybrid-ml',
  tracerColor: '#ff7a00',
  tracerStyle: 'both',
  handedness: 'right',
};

const SAVED_TEE_KEY = 'golf_shot_tracer_tee_anchor';

function loadSavedTee(): ManualAnchors['impact'] {
  try {
    const raw = window.localStorage.getItem(SAVED_TEE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as { x?: number; y?: number };
    if (typeof parsed.x === 'number' && typeof parsed.y === 'number') {
      return { x: parsed.x, y: parsed.y };
    }
  } catch {
    // ignore storage errors
  }
  return null;
}

const MAX_RECORD_MS = 15000;

export function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const mlClientRef = useRef<MlDetectorClient | null>(null);
  const cameraRef = useRef<CameraSession | null>(null);
  const videoFileRef = useRef<VideoFileSession | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordChunksRef = useRef<Blob[]>([]);
  const recordTimerRef = useRef<number | null>(null);
  const recordStartRef = useRef<number>(0);

  // Default to clean upload/dropzone state so desktop visitors never hit a camera error on load
  const [sourceKind, setSourceKind] = useState<InputSourceKind>('idle');
  const [isDragOver, setIsDragOver] = useState(false);
  const [config, setConfig] = useState<TrackerConfig>(DEFAULT_CONFIG);
  const configRef = useRef<TrackerConfig>(DEFAULT_CONFIG);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [anchorEditMode, setAnchorEditMode] = useState<AnchorEditMode>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const [isRecording, setIsRecording] = useState(false);
  const [recordingSec, setRecordingSec] = useState(0);
  const [analysisProgress, setAnalysisProgress] = useState<{
    pct: number;
    label: string;
  } | null>(null);
  const [exportProgress, setExportProgress] = useState<number | null>(null);

  const analysisRef = useRef<ShotAnalysisResult | null>(null);
  const [analysisResult, setAnalysisResult] = useState<ShotAnalysisResult | null>(null);
  const anchorsRef = useRef<ManualAnchors>({ impact: null, apex: null, landing: null });
  const manualCurveRef = useRef<TrajectoryCurve | null>(null);
  const uploadedFileRef = useRef<File | null>(null);
  const backendVideoUrlRef = useRef<string | null>(null);
  const [localBackend, setLocalBackend] = useState<LocalBackendStatus>({
    available: false,
    provider: null,
  });
  const [modelVersion, setModelVersion] = useState<string>('1.0.0');

  const [isPlaying, setIsPlaying] = useState(false);
  const [videoTime, setVideoTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1);

  useEffect(() => {
    configRef.current = config;
  }, [config]);

  useEffect(() => {
    const client = new MlDetectorClient();
    mlClientRef.current = client;
    client.loadFromUrl(new URL('./models/golfball.onnx', document.baseURI).href);
    void checkLocalBackend().then(setLocalBackend);
    fetch(new URL('./models/model_manifest.json', document.baseURI).href)
      .then((r) => (r.ok ? r.json() : null))
      .then((m: { version?: string } | null) => {
        if (m?.version) setModelVersion(m.version);
      })
      .catch(() => {});
    return () => {
      client.dispose();
      clearRecordingTimers();
      cameraRef.current?.stop();
      videoFileRef.current?.dispose();
    };
  }, []);

  const clearRecordingTimers = () => {
    if (recordTimerRef.current !== null) {
      window.clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
  };

  const deactivateCamera = useCallback(() => {
    clearRecordingTimers();
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.stop();
    }
    setIsRecording(false);
    setRecordingSec(0);
    cameraRef.current?.stop();
    cameraRef.current = null;
    const video = videoRef.current;
    if (video) {
      video.pause();
      video.srcObject = null;
    }
    setSourceKind('idle');
    setNotice(null);
  }, []);

  const activateCamera = useCallback(async () => {
    clearRecordingTimers();
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.stop();
    }
    setIsRecording(false);
    setRecordingSec(0);
    setAnalysisProgress(null);
    setExportProgress(null);
    analysisRef.current = null;
    setAnalysisResult(null);
    anchorsRef.current = { impact: null, apex: null, landing: null };
    manualCurveRef.current = null;
    uploadedFileRef.current = null;
    backendVideoUrlRef.current = null;

    videoFileRef.current?.dispose();
    videoFileRef.current = null;
    cameraRef.current?.stop();
    cameraRef.current = null;
    setNotice(null);

    const video = videoRef.current;
    if (!video) return;

    try {
      const session = await startRearCamera(video);
      cameraRef.current = session;
      setSourceKind('camera');
    } catch (err) {
      setSourceKind('idle');
      setNotice(
        err instanceof Error
          ? err.message
          : 'Camera unavailable on this device. Pick or drop a swing video (≤15s) instead.'
      );
    }
  }, []);

  const runShotAnalysis = useCallback(
    async (video: HTMLVideoElement) => {
      setAnalysisProgress({ pct: 8, label: 'Reading swing frames...' });
      setNotice(null);
      analysisRef.current = null;
      backendVideoUrlRef.current = null;
      setAnalysisResult(null);

      try {
        let res: ShotAnalysisResult;
        if (localBackend.available && uploadedFileRef.current) {
          setAnalysisProgress({
            pct: 35,
            label: `Tracing on local ${localBackend.provider === 'DmlExecutionProvider' ? 'GPU' : 'engine'}...`,
          });
          const backendRes = await traceWithLocalBackend(
            uploadedFileRef.current,
            anchorsRef.current,
            configRef.current
          );
          res = backendRes.analysis;
          backendVideoUrlRef.current = backendRes.tracedVideoUrl;
        } else {
          res = await analyzeRecordedShot(
            video,
            mlClientRef.current,
            configRef.current,
            anchorsRef.current,
            (pct, label) => setAnalysisProgress({ pct, label }),
            uploadedFileRef.current
          );
        }
        analysisRef.current = res;
        setAnalysisResult(res);
        setAnalysisProgress(null);
        if (res.status === 'no_ball_detected') {
          setNotice(
            res.failureMessage ??
              'No ball detected. Try Tap Tee + Tap Landing to trace manually.'
          );
        }
        video.playbackRate = 1;
        setPlaybackRate(1);
        await video.play();
        setIsPlaying(true);
      } catch (err) {
        setAnalysisProgress(null);
        setNotice(err instanceof Error ? err.message : 'Shot analysis failed.');
      }
    },
    [localBackend]
  );

  const loadAndAnalyzeFile = useCallback(
    async (file: File) => {
      const video = videoRef.current;
      if (!video) return;

      cameraRef.current?.stop();
      cameraRef.current = null;
      videoFileRef.current?.dispose();
      setNotice(null);
      const savedTee = loadSavedTee();
      anchorsRef.current = { impact: savedTee, apex: null, landing: null };
      manualCurveRef.current = null;
      uploadedFileRef.current = file;
      backendVideoUrlRef.current = null;

      try {
        const session = await loadVideoFile(video, file);
        const durErr = validateClipDuration(video.duration);
        if (durErr) {
          session.dispose();
          setNotice(durErr);
          setSourceKind('idle');
          return;
        }
        videoFileRef.current = session;
        setSourceKind('video');
        setVideoDuration(video.duration || 0);
        setVideoTime(0);
        await runShotAnalysis(video);
      } catch (err) {
        setSourceKind('idle');
        setNotice(err instanceof Error ? err.message : 'Could not open video file.');
      }
    },
    [runShotAnalysis]
  );

  const handleToggleRecord = () => {
    if (isRecording) {
      clearRecordingTimers();
      setIsRecording(false);
      if (recorderRef.current && recorderRef.current.state !== 'inactive') {
        recorderRef.current.stop();
      }
      return;
    }

    const stream = cameraRef.current?.stream;
    if (!stream) {
      setNotice('Camera is not active.');
      return;
    }
    if (typeof MediaRecorder === 'undefined') {
      setNotice('Video recording is not supported in this browser. Use Pick Video instead.');
      return;
    }

    const mimeCandidates = [
      'video/mp4;codecs=avc1',
      'video/mp4',
      'video/webm;codecs=vp9',
      'video/webm',
    ];
    const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';

    recordChunksRef.current = [];
    let discarded = false;
    const recorder = mimeType
      ? new MediaRecorder(stream, { mimeType })
      : new MediaRecorder(stream);

    recorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recordChunksRef.current.push(e.data);
    };

    recorder.onstop = () => {
      clearRecordingTimers();
      setIsRecording(false);
      if (discarded) {
        recordChunksRef.current = [];
        return;
      }
      const blob = new Blob(recordChunksRef.current, {
        type: mimeType || 'video/mp4',
      });
      recordChunksRef.current = [];
      if (blob.size < 1024) return;
      const ext = mimeType.includes('webm') ? 'webm' : 'mp4';
      const file = new File([blob], `shot.${ext}`, { type: blob.type });
      void loadAndAnalyzeFile(file);
    };

    recorderRef.current = recorder;
    recordStartRef.current = performance.now();
    setRecordingSec(0);
    setIsRecording(true);
    setNotice(null);
    recorder.start(250);

    recordTimerRef.current = window.setInterval(() => {
      const elapsedMs = performance.now() - recordStartRef.current;
      setRecordingSec(elapsedMs / 1000);
      if (elapsedMs >= MAX_RECORD_MS) {
        discarded = true;
        clearRecordingTimers();
        setIsRecording(false);
        setRecordingSec(0);
        if (recorder.state !== 'inactive') recorder.stop();
        setNotice('Recording exceeded 15 seconds and was discarded. Record just the swing & shot.');
      }
    }, 100);
  };

  const handleSaveVideo = async () => {
    const video = videoRef.current;
    if (!video || exportProgress !== null) return;
    setExportProgress(1);
    setNotice(null);
    try {
      let blob: Blob;
      let filename = 'golf-shot-traced.mp4';
      if (backendVideoUrlRef.current) {
        setExportProgress(50);
        const resp = await fetch(backendVideoUrlRef.current);
        if (!resp.ok) throw new Error('Failed to fetch traced MP4 from local engine.');
        blob = await resp.blob();
        setExportProgress(100);
      } else {
        const exported = await exportTracedVideo(
          video,
          analysisRef.current,
          manualCurveRef.current,
          anchorsRef.current,
          configRef.current.tracerColor,
          configRef.current.tracerStyle,
          (pct) => setExportProgress(pct)
        );
        blob = exported.blob;
        filename = exported.filename;
      }

      const file = new File([blob], filename, { type: blob.type });
      if (
        typeof navigator.canShare === 'function' &&
        navigator.canShare({ files: [file] })
      ) {
        await navigator.share({ files: [file], title: 'Golf Shot Tracer' });
      } else {
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        a.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 4000);
      }
    } catch (err) {
      if (err instanceof Error && err.name !== 'AbortError') {
        setNotice(err.message || 'Could not export video.');
      }
    } finally {
      setExportProgress(null);
    }
  };

  useEffect(() => {
    let rafId = 0;
    let disposed = false;
    let lastTimeSync = 0;

    const draw = (nowMs: number) => {
      if (disposed) return;
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (video && canvas) {
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        const targetW = Math.round(canvas.clientWidth * dpr);
        const targetH = Math.round(canvas.clientHeight * dpr);
        if (targetW > 0 && targetH > 0 && (canvas.width !== targetW || canvas.height !== targetH)) {
          canvas.width = targetW;
          canvas.height = targetH;
        }
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          const vw = video.videoWidth;
          const vh = video.videoHeight;
          if (vw > 0 && vh > 0) {
            const rect = computeVideoDisplayRect(canvas.width, canvas.height, vw, vh);
            if (analysisRef.current) {
              renderAnalyzedShot(
                ctx,
                rect,
                analysisRef.current,
                video.currentTime,
                configRef.current.tracerColor,
                configRef.current.tracerStyle
              );
            }
            if (manualCurveRef.current || anchorsRef.current.impact || anchorsRef.current.landing) {
              renderShotTracer(
                ctx,
                rect,
                manualCurveRef.current,
                anchorsRef.current,
                configRef.current.tracerColor,
                1
              );
            }
          }
        }
        if (!video.paused && nowMs - lastTimeSync > 90) {
          lastTimeSync = nowMs;
          setVideoTime(video.currentTime);
        }
      }
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
    };
  }, []);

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

  const refreshManualCurve = () => {
    manualCurveRef.current = fitShotTrajectory([], anchorsRef.current);
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (sourceKind === 'idle') return;
    const hit = getNormFromPointer(e);
    if (!hit || !hit.norm) return;

    if (anchorEditMode) {
      anchorsRef.current[anchorEditMode] = hit.norm;
      refreshManualCurve();
      draggingAnchorRef.current = anchorEditMode;
      e.currentTarget.setPointerCapture(e.pointerId);
      return;
    }

    for (const key of ['impact', 'apex', 'landing'] as const) {
      const pt = anchorsRef.current[key];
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
    anchorsRef.current[draggingAnchorRef.current] = hit.norm;
    refreshManualCurve();
  };

  const handleCanvasPointerUp = () => {
    if (draggingAnchorRef.current && anchorEditMode) {
      setAnchorEditMode(null);
    }
    draggingAnchorRef.current = null;
  };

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
    const next = Math.max(0, Math.min(v.duration || 0, v.currentTime + delta / 30));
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

  const localEngineLabel = localBackend.available
    ? localBackend.provider === 'DmlExecutionProvider'
      ? 'Offline GPU'
      : 'Offline CPU'
    : null;

  return (
    <div className="web-shell">
      <main className="app-frame">
        {/* Bold Editorial Header */}
        <header className="brand-header">
          <h1 className="brand-title">GOLF SHOT</h1>
          <div className="brand-row">
            <span className="brand-title">TRACER</span>
            <button
              type="button"
              className="version-pill"
              onClick={() => setSettingsOpen(true)}
            >
              v{modelVersion}
            </button>
            <span className={`engine-tag ${localBackend.available ? 'gpu' : ''}`}>
              {localEngineLabel ?? 'Web ONNX'}
            </span>
          </div>
        </header>

        {/* Outlined Video / Canvas Stage */}
        <section
          className={`viewport-card ${isDragOver ? 'drag-over' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragOver(true);
          }}
          onDragLeave={() => setIsDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragOver(false);
            const file = e.dataTransfer.files?.[0];
            if (file && file.type.startsWith('video/')) {
              void loadAndAnalyzeFile(file);
            }
          }}
        >
          <video ref={videoRef} className="video-layer" playsInline muted autoPlay />
          <canvas
            ref={canvasRef}
            className="canvas-layer"
            onPointerDown={handleCanvasPointerDown}
            onPointerMove={handleCanvasPointerMove}
            onPointerUp={handleCanvasPointerUp}
          />

          {sourceKind === 'idle' && !analysisProgress && (
            <label className="empty-dropzone">
              <div className="empty-icon">⛳</div>
              <strong>Drop or Pick a Golf Swing Video</strong>
              <span>MP4 or MOV up to 15s · Runs offline on local GPU or directly in your browser</span>
              <input
                type="file"
                accept="video/*"
                hidden
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void loadAndAnalyzeFile(file);
                  e.currentTarget.value = '';
                }}
              />
            </label>
          )}

          {analysisProgress && (
            <div className="viewport-overlay">
              <div />
              <div className="progress-card">
                <div className="progress-head">
                  <span>{analysisProgress.label}</span>
                  <strong>{analysisProgress.pct}%</strong>
                </div>
                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{ width: `${Math.max(4, analysisProgress.pct)}%` }}
                  />
                </div>
              </div>
              <div />
            </div>
          )}
        </section>

        {sourceKind === 'video' && !analysisProgress && (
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
          onSelectCamera={() => void activateCamera()}
          onTurnOffCamera={deactivateCamera}
          onUploadVideo={(f) => void loadAndAnalyzeFile(f)}
          config={config}
          onUpdateConfig={(patch) => setConfig((prev) => ({ ...prev, ...patch }))}
          isRecording={isRecording}
          recordingSec={recordingSec}
          onToggleRecord={handleToggleRecord}
          analysisProgress={analysisProgress}
          analysisResult={analysisResult}
          onReanalyze={() => {
            if (videoRef.current) void runShotAnalysis(videoRef.current);
          }}
          onSaveVideo={() => void handleSaveVideo()}
          exportProgress={exportProgress}
          settingsOpen={settingsOpen}
          onToggleSettings={(open) =>
            setSettingsOpen((prev) => (typeof open === 'boolean' ? open : !prev))
          }
          anchorEditMode={anchorEditMode}
          onSetAnchorEditMode={setAnchorEditMode}
          onClearAnchors={() => {
            anchorsRef.current = { impact: null, apex: null, landing: null };
            manualCurveRef.current = null;
            try {
              window.localStorage.removeItem(SAVED_TEE_KEY);
            } catch {
              // ignore storage errors
            }
          }}
          notice={notice}
          onDismissNotice={() => setNotice(null)}
          localEngineLabel={localEngineLabel}
          modelVersion={modelVersion}
        />
      </main>
    </div>
  );
}

export default App;
