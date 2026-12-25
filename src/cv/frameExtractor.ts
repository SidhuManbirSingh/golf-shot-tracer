export interface ExtractedFrames {
  times: number[];
  lums: Uint8Array[];
  width: number;
  height: number;
}

function seekVideoFallback(video: HTMLVideoElement, timeSec: number): Promise<void> {
  const dur = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 15;
  const target = Math.max(0, Math.min(Math.max(0, dur - 0.015), timeSec));

  if (Math.abs(video.currentTime - target) < 0.004 && video.readyState >= 2) {
    return Promise.resolve();
  }

  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      video.removeEventListener('seeked', finish);
      window.clearTimeout(timer);
      resolve();
    };
    const timer = window.setTimeout(finish, 450);
    video.addEventListener('seeked', finish);
    video.currentTime = target;
  });
}

function captureLumFromVideo(
  video: HTMLVideoElement,
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number
): Uint8Array {
  ctx.drawImage(video, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const lum = new Uint8Array(w * h);
  for (let p = 0, idx = 0; idx < lum.length; idx++, p += 4) {
    lum[idx] = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
  }
  return lum;
}

/**
 * Extracts distinct video frames using playback-driven `requestVideoFrameCallback`
 * (eliminating Safari/Chrome keyframe-seek deadlocks), with clean seek fallback.
 */
export async function extractVideoFrames(
  video: HTMLVideoElement,
  maxWidth: number,
  onProgress: (pct: number, label: string) => void
): Promise<ExtractedFrames> {
  const duration = video.duration;
  const vw = video.videoWidth || 720;
  const vh = video.videoHeight || 1280;
  const w = Math.min(maxWidth, vw);
  const h = Math.max(160, Math.round((vh / vw) * w));

  const workCanvas = document.createElement('canvas');
  workCanvas.width = w;
  workCanvas.height = h;
  const workCtx = workCanvas.getContext('2d', { willReadFrequently: true })!;

  type RVFCVideo = HTMLVideoElement & {
    requestVideoFrameCallback?: (
      cb: (now: number, meta: { mediaTime: number }) => void
    ) => number;
    cancelVideoFrameCallback?: (id: number) => void;
  };
  const rvfcVideo = video as RVFCVideo;

  // Use playback-driven extraction when requestVideoFrameCallback is available
  if (typeof rvfcVideo.requestVideoFrameCallback === 'function') {
    const times: number[] = [];
    const lums: Uint8Array[] = [];

    const prevLoop = video.loop;
    const prevRate = video.playbackRate;
    video.loop = false;
    video.pause();
    await seekVideoFallback(video, 0);

    await new Promise<void>((resolve) => {
      let done = false;
      let cbId = 0;
      let lastMediaTime = -1;

      const finish = () => {
        if (done) return;
        done = true;
        video.removeEventListener('ended', finish);
        window.clearTimeout(safetyTimer);
        if (cbId && rvfcVideo.cancelVideoFrameCallback) {
          rvfcVideo.cancelVideoFrameCallback(cbId);
        }
        video.pause();
        resolve();
      };

      const safetyTimer = window.setTimeout(finish, Math.max(8000, duration * 1500));
      video.addEventListener('ended', finish);

      const onFrame = (_now: number, meta: { mediaTime: number }) => {
        if (done) return;
        const mt = meta.mediaTime;
        if (mt - lastMediaTime >= 0.014) {
          lastMediaTime = mt;
          times.push(mt);
          lums.push(captureLumFromVideo(video, workCtx, w, h));
          onProgress(
            Math.min(45, Math.round((mt / Math.max(0.1, duration)) * 45)),
            'Reading swing frames...'
          );
        }
        if (video.ended || mt >= duration - 0.02) {
          finish();
          return;
        }
        cbId = rvfcVideo.requestVideoFrameCallback!(onFrame);
      };

      cbId = rvfcVideo.requestVideoFrameCallback!(onFrame);
      video.playbackRate = duration < 3.5 ? 1.0 : 1.5;
      video.play().catch(() => finish());
    });

    video.loop = prevLoop;
    video.playbackRate = prevRate;

    if (lums.length >= 12) {
      return { times, lums, width: w, height: h };
    }
  }

  // Fallback: 30fps seek extraction
  const times: number[] = [];
  const lums: Uint8Array[] = [];
  let cursor = 0;
  while (cursor < duration - 0.015 && times.length < 440) {
    await seekVideoFallback(video, cursor);
    times.push(cursor);
    lums.push(captureLumFromVideo(video, workCtx, w, h));
    cursor += 1 / 30;
    if (times.length % 5 === 0) {
      onProgress(Math.min(45, Math.round((cursor / Math.max(0.1, duration)) * 45)), 'Reading swing frames...');
    }
  }
  return { times, lums, width: w, height: h };
}
