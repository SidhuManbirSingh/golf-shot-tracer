import type { ManualAnchors, ShotAnalysisResult, TracerStyle, TrajectoryCurve } from '../cv/types.ts';
import { computeVideoDisplayRect, renderAnalyzedShot, renderShotTracer } from './tracerRenderer.ts';

/**
 * Composites the video + traced arc + carry badge onto an offscreen canvas
 * and records an MP4/WebM clip ready to download or share on mobile Safari.
 */
export async function exportTracedVideo(
  video: HTMLVideoElement,
  analysis: ShotAnalysisResult | null,
  manualCurve: TrajectoryCurve | null,
  anchors: ManualAnchors,
  color: string,
  style: TracerStyle,
  onProgress: (pct: number) => void
): Promise<{ blob: Blob; filename: string }> {
  const vw = video.videoWidth || 720;
  const vh = video.videoHeight || 1280;
  const scale = Math.min(1, 720 / Math.max(vw, vh));
  const cw = Math.max(240, Math.round(vw * scale));
  const ch = Math.max(240, Math.round(vh * scale));

  const canvas = document.createElement('canvas');
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext('2d')!;

  const stream = canvas.captureStream(30);
  const mimeCandidates = [
    'video/mp4;codecs=avc1',
    'video/mp4',
    'video/webm;codecs=vp9',
    'video/webm',
  ];
  const mimeType = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';
  const recorder = mimeType
    ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 4_000_000 })
    : new MediaRecorder(stream);

  const chunks: Blob[] = [];
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };

  const prevLoop = video.loop;
  const prevRate = video.playbackRate;
  const prevTime = video.currentTime;
  const wasPaused = video.paused;

  video.pause();
  video.loop = false;
  video.playbackRate = 1;
  await new Promise<void>((resolve) => {
    const t = window.setTimeout(resolve, 400);
    video.addEventListener(
      'seeked',
      () => {
        window.clearTimeout(t);
        resolve();
      },
      { once: true }
    );
    video.currentTime = 0;
  });

  const rect = computeVideoDisplayRect(cw, ch, vw, vh);
  const duration = Math.max(0.1, video.duration || 4);

  const blob = await new Promise<Blob>((resolve) => {
    let rafId = 0;
    let finished = false;

    const finish = () => {
      if (finished) return;
      finished = true;
      cancelAnimationFrame(rafId);
      video.removeEventListener('ended', finish);
      if (recorder.state !== 'inactive') recorder.stop();
    };

    recorder.onstop = () => {
      resolve(new Blob(chunks, { type: mimeType || 'video/mp4' }));
    };

    const drawFrame = () => {
      if (finished) return;
      ctx.drawImage(video, 0, 0, cw, ch);

      if (analysis) {
        renderAnalyzedShot(ctx, rect, analysis, video.currentTime, color, style);
        if (video.currentTime >= analysis.impactTimeSec) {
          const curFlight = Math.max(
            0,
            Math.min(video.currentTime, analysis.endTimeSec) - analysis.impactTimeSec
          );
          const pill = analysis.estCarryMeters
            ? `Carry: ~${analysis.estCarryMeters}m (1st Bounce) | ${curFlight.toFixed(2)}s`
            : `Flight: ${curFlight.toFixed(2)}s`;
          ctx.save();
          ctx.fillStyle = 'rgba(10, 14, 20, 0.82)';
          ctx.fillRect(14, 14, 290, 32);
          ctx.fillStyle = '#f8fafc';
          ctx.font = '600 13px -apple-system, BlinkMacSystemFont, sans-serif';
          ctx.fillText(pill, 22, 34);
          ctx.restore();
        }
      }

      if (manualCurve || anchors.impact || anchors.landing) {
        renderShotTracer(ctx, rect, manualCurve, anchors, color, 1);
      }

      onProgress(Math.min(99, Math.round((video.currentTime / duration) * 100)));
      if (video.ended) {
        finish();
        return;
      }
      rafId = requestAnimationFrame(drawFrame);
    };

    video.addEventListener('ended', finish);
    recorder.start(200);
    rafId = requestAnimationFrame(drawFrame);
    void video.play();
  });

  video.loop = prevLoop;
  video.playbackRate = prevRate;
  video.currentTime = prevTime;
  if (wasPaused) video.pause();

  onProgress(100);
  const ext = mimeType.includes('webm') ? 'webm' : 'mp4';
  return { blob, filename: `golf-shot-traced.${ext}` };
}
