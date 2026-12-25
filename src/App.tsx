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
  tracerColor: '#f97316',
  tracerStyle: 'both',
};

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

  const [sourceKind, setSourceKind] = useState<InputSourceKind>('camera');
  const [config, setConfig] = useState<TrackerConfig>(DEFAULT_CONFIG);
  const configRef = useRef<TrackerConfig>(DEFAULT_CONFIG);

  const [settingsOpen, setSettingsOpen] = useState(false);
  const [anchorEditMode, setAnchorEditMode] = useState<AnchorEditMode>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [showTeeHint, setShowTeeHint] = useState(true);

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
    return () => {
      client.dispose();
    };
  }, []);

  const clearRecordingTimers = () => {
    if (recordTimerRef.current !== null) {
      window.clearInterval(recordTimerRef.current);
      recordTimerRef.current = null;
    }
  };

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
    setShowTeeHint(true);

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
      setNotice(
        err instanceof Error
          ? err.message
          : 'Camera unavailable. You can upload a swing video (≤15s) to test.'
      );
    }
  }, []);

  useEffect(() => {
    void activateCamera();
    return () => {
      clearRecordingTimers();
      cameraRef.current?.stop();
      videoFileRef.current?.dispose();
    };
  }, [activateCamera]);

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
            (pct, label) => setAnalysisProgress({ pct, label })
          );
        }
        analysisRef.current = res;
        setAnalysisResult(res);
        setAnalysisProgress(null);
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
      setShowTeeHint(false);
      anchorsRef.current = { impact: null, apex: null, landing: null };
      manualCurveRef.current = null;
      uploadedFileRef.current = file;
      backendVideoUrlRef.current = null;

      try {
        const session = await loadVideoFile(video, file);
        const durErr = validateClipDuration(video.duration);
        if (durErr) {
          session.dispose();
          setNotice(durErr);
          void activateCamera();
          return;
        }
        videoFileRef.current = session;
        setSourceKind('video');
        setVideoDuration(video.duration || 0);
        setVideoTime(0);
        await runShotAnalysis(video);
      } catch (err) {
        setNotice(err instanceof Error ? err.message : 'Could not open video file.');
      }
    },
    [activateCamera, runShotAnalysis]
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
      setNotice('Rear camera is not active.');
      return;
    }
    if (typeof MediaRecorder === 'undefined') {
      setNotice('Video recording is not supported in this browser. Use Upload Video instead.');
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
    setShowTeeHint(false);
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
    const hit = getNormFromPointer(e);
    if (!hit || !hit.norm) return;

    if (sourceKind === 'camera' && !isRecording && showTeeHint) {
      if (hit.norm.y >= 0.42) {
        anchorsRef.current.impact = hit.norm;
        setShowTeeHint(false);
      }
      return;
    }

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
        showTeeHint={showTeeHint}
        settingsOpen={settingsOpen}
        onToggleSettings={(open) =>
          setSettingsOpen((prev) => (typeof open === 'boolean' ? open : !prev))
        }
        anchorEditMode={anchorEditMode}
        onSetAnchorEditMode={setAnchorEditMode}
        onClearAnchors={() => {
          anchorsRef.current = { impact: null, apex: null, landing: null };
          manualCurveRef.current = null;
        }}
        notice={notice}
        onDismissNotice={() => setNotice(null)}
        localEngineLabel={
          localBackend.available
            ? localBackend.provider === 'DmlExecutionProvider'
              ? 'Offline GPU'
              : 'Offline CPU'
            : null
        }
      />
    </main>
  );
}

export default App;
