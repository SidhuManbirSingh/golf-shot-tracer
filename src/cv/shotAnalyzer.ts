import type { MlDetectorClient } from '../ml/mlDetectorClient.ts';
import { extractVideoFrames } from './frameExtractor.ts';
import { computeCameraStabilization } from './stabilizer.ts';
import type {
  BBox,
  ManualAnchors,
  NormalizedPoint,
  ShotAnalysisResult,
  TrackerConfig,
} from './types.ts';

export const MAX_CLIP_DURATION_SEC = 15.5;

export function validateClipDuration(durationSec: number): string | null {
  if (!Number.isFinite(durationSec) || durationSec <= 0) {
    return 'Unable to read video duration.';
  }
  if (durationSec > MAX_CLIP_DURATION_SEC) {
    return 'Clip is over 15 seconds — please record or upload just the swing and ball flight (≤15s).';
  }
  return null;
}

/**
 * Common-sense tee-position resolver:
 * - Ignores accidental taps in the sky/upper range (y < 0.42)
 * - Snaps valid mat taps to the nearest auto-detected non-tray ball within 0.06
 * - Falls back to the strongest vanished auto-detected tee cluster
 */
export function resolveTeePosition(
  manualImpact: NormalizedPoint | null,
  autoClusters: Array<{ wx: number; wy: number; count: number; persist: number }>
): { wx: number; wy: number } {
  const validAuto = autoClusters
    .filter((c) => c.persist < 0.40)
    .sort((a, b) => b.count - a.count);

  const fallback =
    validAuto[0] ??
    autoClusters.slice().sort((a, b) => a.persist - b.persist)[0] ?? {
      wx: 0.65,
      wy: 0.84,
    };

  if (!manualImpact || manualImpact.y < 0.42) {
    return { wx: fallback.wx, wy: fallback.wy };
  }

  // Snap valid tap to nearest detected non-tray ball if close
  let nearest: { wx: number; wy: number } | null = null;
  let bestDist = 0.065;
  for (const c of validAuto) {
    const d = Math.hypot(c.wx - manualImpact.x, c.wy - manualImpact.y);
    if (d < bestDist) {
      bestDist = d;
      nearest = { wx: c.wx, wy: c.wy };
    }
  }
  return nearest ?? { wx: manualImpact.x, wy: manualImpact.y };
}

/**
 * Computes 3-frame stabilized bidirectional temporal innovation:
 * - Positive top-hat `curr - max(prev, next)` for bright balls on dark sky / green turf
 * - Negative silhouette `min(prev, next) - curr` where background >= 160 (overcast white sky)
 */
export function computeStabilizedTopHat(
  prevLum: Uint8Array,
  currLum: Uint8Array,
  nextLum: Uint8Array,
  w: number,
  h: number,
  dxPrev: number,
  dyPrev: number,
  dxNext: number,
  dyNext: number
): Uint8Array {
  const out = new Uint8Array(w * h);
  const dpx = Math.round(dxPrev);
  const dpy = Math.round(dyPrev);
  const dnx = Math.round(dxNext);
  const dny = Math.round(dyNext);

  for (let y = 0; y < h; y++) {
    const yp = Math.max(0, Math.min(h - 1, y - dpy));
    const yn = Math.max(0, Math.min(h - 1, y - dny));
    const row = y * w;
    const rowP = yp * w;
    const rowN = yn * w;
    for (let x = 0; x < w; x++) {
      const xp = Math.max(0, Math.min(w - 1, x - dpx));
      const xn = Math.max(0, Math.min(w - 1, x - dnx));
      const pVal = prevLum[rowP + xp];
      const nVal = nextLum[rowN + xn];
      const cVal = currLum[row + x];
      const bgMax = pVal > nVal ? pVal : nVal;
      const bgMin = pVal < nVal ? pVal : nVal;

      if (bgMin >= 160) {
        const darkDiff = bgMin - cVal;
        const brightDiff = cVal - bgMax;
        out[row + x] =
          darkDiff > brightDiff
            ? darkDiff > 0
              ? darkDiff
              : 0
            : brightDiff > 0
              ? brightDiff
              : 0;
      } else {
        const diff = cVal - bgMax;
        out[row + x] = diff > 0 ? diff : 0;
      }
    }
  }
  return out;
}

interface TopHatBlob {
  x: number;
  y: number;
  score: number;
}

function findTopHatBlobsInRoi(
  tophat: Uint8Array,
  lum: Uint8Array,
  w: number,
  h: number,
  roi: BBox,
  minDiff: number,
  minLum: number,
  allowStreak: boolean
): TopHatBlob[] {
  const rx1 = Math.max(0, Math.floor(roi.x * w));
  const ry1 = Math.max(0, Math.floor(roi.y * h));
  const rx2 = Math.min(w - 1, Math.ceil((roi.x + roi.w) * w));
  const ry2 = Math.min(h - 1, Math.ceil((roi.y + roi.h) * h));
  const rw = rx2 - rx1 + 1;
  const rh = ry2 - ry1 + 1;
  if (rw < 8 || rh < 8) return [];

  const visited = new Uint8Array(rw * rh);
  const queue = new Int32Array(rw * rh);
  const blobs: TopHatBlob[] = [];

  for (let ly = 0; ly < rh; ly++) {
    for (let lx = 0; lx < rw; lx++) {
      const lIdx = ly * rw + lx;
      if (visited[lIdx]) continue;
      const gIdx = (ry1 + ly) * w + (rx1 + lx);
      if (tophat[gIdx] < minDiff) continue;
      if (lum[gIdx] < minLum && lum[gIdx] < 160) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = lIdx;
      visited[lIdx] = 1;

      let area = 0;
      let sumX = 0;
      let sumY = 0;
      let minX = lx;
      let maxX = lx;
      let minY = ly;
      let maxY = ly;
      let peak = 0;

      while (head < tail) {
        const cur = queue[head++];
        const cx = cur % rw;
        const cy = (cur / rw) | 0;
        const gi = (ry1 + cy) * w + (rx1 + cx);

        area++;
        sumX += rx1 + cx;
        sumY += ry1 + cy;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;
        if (tophat[gi] > peak) peak = tophat[gi];

        const neighbors = [
          cx > 0 ? cur - 1 : -1,
          cx + 1 < rw ? cur + 1 : -1,
          cy > 0 ? cur - rw : -1,
          cy + 1 < rh ? cur + rw : -1,
        ];
        for (const n of neighbors) {
          if (n < 0 || visited[n]) continue;
          const nx = n % rw;
          const ny = (n / rw) | 0;
          const ngi = (ry1 + ny) * w + (rx1 + nx);
          if (tophat[ngi] >= minDiff && (lum[ngi] >= minLum || lum[ngi] >= 160)) {
            visited[n] = 1;
            queue[tail++] = n;
          }
        }
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const asp = Math.max(bw, bh) / Math.max(1, Math.min(bw, bh));
      if (allowStreak) {
        if (area < 2 || area > 500 || asp > 11.0) continue;
      } else {
        if (area < 2 || area > 95 || asp > 3.5) continue;
      }

      blobs.push({
        x: (sumX / area + 0.5) / w,
        y: (sumY / area + 0.5) / h,
        score: Math.min(0.95, peak / 80),
      });
    }
  }

  return blobs;
}

function makeRoi(cx: number, cy: number, sizeW: number, sizeH: number): BBox {
  const x = Math.max(0, Math.min(1 - sizeW, cx - sizeW * 0.5));
  const y = Math.max(0, Math.min(1 - sizeH, cy - sizeH * 0.5));
  return { x, y, w: Math.min(1, sizeW), h: Math.min(1, sizeH) };
}

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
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
    const timer = window.setTimeout(finish, 400);
    video.addEventListener('seeked', finish);
    video.currentTime = target;
  });
}

function yieldToPaint(): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, 0));
}

async function captureFrameRgba(
  video: HTMLVideoElement,
  timeSec: number,
  canvas: HTMLCanvasElement,
  ctx: CanvasRenderingContext2D,
  enhanceBrightSky: boolean
): Promise<Uint8ClampedArray> {
  await seekVideo(video, timeSec);
  if (enhanceBrightSky) {
    ctx.filter = 'contrast(1.22) brightness(0.88)';
  } else {
    ctx.filter = 'none';
  }
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  ctx.filter = 'none';
  return ctx.getImageData(0, 0, canvas.width, canvas.height).data;
}

/**
 * Playback-driven, sub-pixel LK stabilized shot analyzer with auto white-sky adaptation.
 */
export async function analyzeRecordedShot(
  video: HTMLVideoElement,
  mlClient: MlDetectorClient | null,
  _config: TrackerConfig,
  manualAnchors: ManualAnchors,
  onProgress: (pct: number, label: string) => void
): Promise<ShotAnalysisResult> {
  const duration = video.duration;
  const durErr = validateClipDuration(duration);
  if (durErr) {
    throw new Error(durErr);
  }

  // 1. Playback-driven distinct frame extraction
  const extracted = await extractVideoFrames(video, 340, onProgress);
  const { times, lums, width: w, height: h } = extracted;
  const frameCount = lums.length;

  // Detect bright/overcast sky automatically
  let skySum = 0;
  let skyCnt = 0;
  const skyStart = Math.floor(h * 0.05) * w;
  const skyEnd = Math.floor(h * 0.35) * w;
  for (let p = skyStart; p < skyEnd; p += 4) {
    skySum += lums[0][p];
    skyCnt++;
  }
  const meanSkyLum = skyCnt > 0 ? skySum / skyCnt : 100;
  const isBrightSky = meanSkyLum >= 160;

  // 2. Sub-pixel Pyramidal LK camera stabilization
  onProgress(48, 'Stabilizing camera...');
  await yieldToPaint();
  const { cumDxNorm, cumDyNorm } = computeCameraStabilization(lums, w, h);

  // 3. Smart Tee-Ball Lock (auto + common-sense tap check + tray ball rejection)
  onProgress(55, 'Locating tee & impact...');
  await yieldToPaint();
  if (mlClient && mlClient.getStatus() === 'loading') {
    await mlClient.waitUntilReady(6000);
  }
  const hasMl = mlClient?.getStatus() === 'ready';

  const vw = video.videoWidth || 720;
  const vh = video.videoHeight || 1280;
  const mlW = Math.min(640, vw);
  const mlH = Math.max(240, Math.round((vh / vw) * mlW));
  const mlCanvas = document.createElement('canvas');
  mlCanvas.width = mlW;
  mlCanvas.height = mlH;
  const mlCtx = mlCanvas.getContext('2d', { willReadFrequently: true })!;

  const autoClusters: Array<{ wx: number; wy: number; count: number; persist: number }> = [];
  if (hasMl) {
    const matRoi: BBox = { x: 0.30, y: 0.50, w: 0.65, h: 0.44 };
    const teeCands: Array<{ wx: number; wy: number }> = [];
    const earlyEnd = Math.max(6, Math.floor(frameCount * 0.35));
    const step = Math.max(2, Math.floor(earlyEnd / 8));
    for (let i = 0; i < earlyEnd; i += step) {
      const rgba = await captureFrameRgba(video, times[i], mlCanvas, mlCtx, isBrightSky);
      const dets = await mlClient!.detectRoi(rgba, mlW, mlH, matRoi, 0.14);
      for (const d of dets) {
        teeCands.push({
          wx: d.centroid.x - cumDxNorm[i],
          wy: d.centroid.y - cumDyNorm[i],
        });
      }
    }

    for (const p of teeCands) {
      if (autoClusters.some((c) => Math.hypot(c.wx - p.wx, c.wy - p.wy) <= 0.035)) continue;
      const cl = teeCands.filter((q) => Math.hypot(q.wx - p.wx, q.wy - p.wy) <= 0.03);
      if (cl.length >= 2) {
        const cwx = cl.reduce((s, q) => s + q.wx, 0) / cl.length;
        const cwy = cl.reduce((s, q) => s + q.wy, 0) / cl.length;
        // Check persistence in post-swing frames (tray balls stay!)
        let postHits = 0;
        let postChecks = 0;
        for (let pi = Math.floor(frameCount * 0.55); pi < Math.floor(frameCount * 0.85); pi += Math.max(4, Math.floor(frameCount / 18))) {
          const px = cwx + cumDxNorm[pi];
          const py = cwy + cumDyNorm[pi];
          if (px > 0.08 && px < 0.92 && py > 0.08 && py < 0.92) {
            postChecks++;
            const rgba = await captureFrameRgba(video, times[pi], mlCanvas, mlCtx, isBrightSky);
            const dets = await mlClient!.detectRoi(rgba, mlW, mlH, makeRoi(px, py, 0.20, 0.16), 0.16);
            if (dets.some((d) => Math.hypot(d.centroid.x - px, d.centroid.y - py) <= 0.04)) {
              postHits++;
            }
          }
        }
        autoClusters.push({
          wx: cwx,
          wy: cwy,
          count: cl.length,
          persist: postHits / Math.max(1, postChecks),
        });
      }
    }
  }

  const { wx: teeWx, wy: teeWy } = resolveTeePosition(manualAnchors.impact, autoClusters);

  // Detect impact frame t0 (sustained absence > 0.25s)
  let t0 = Math.min(frameCount - 10, 10);
  if (hasMl) {
    let lastPresent = 0;
    for (let i = 0; i < frameCount - 5; i += 2) {
      const tx = teeWx + cumDxNorm[i];
      const ty = teeWy + cumDyNorm[i];
      const rgba = await captureFrameRgba(video, times[i], mlCanvas, mlCtx, isBrightSky);
      const dets = await mlClient!.detectRoi(rgba, mlW, mlH, makeRoi(tx, ty, 0.22, 0.16), 0.12);
      const hit = dets.some((d) => Math.hypot(d.centroid.x - tx, d.centroid.y - ty) <= 0.055);
      if (hit) {
        lastPresent = i;
      } else if (lastPresent > 0 && times[i] - times[lastPresent] > 0.25) {
        break;
      }
    }
    t0 = lastPresent;
    for (let i = lastPresent; i < Math.min(frameCount - 4, lastPresent + 4); i++) {
      const tx = teeWx + cumDxNorm[i];
      const ty = teeWy + cumDyNorm[i];
      const rgba = await captureFrameRgba(video, times[i], mlCanvas, mlCtx, isBrightSky);
      const dets = await mlClient!.detectRoi(rgba, mlW, mlH, makeRoi(tx, ty, 0.22, 0.16), 0.12);
      if (dets.some((d) => Math.hypot(d.centroid.x - tx, d.centroid.y - ty) <= 0.055)) {
        t0 = i;
      }
    }
  }

  // 4. Sliding-box follow from tee
  onProgress(65, 'Tracking ball flight...');
  await yieldToPaint();
  const minDiff = isBrightSky ? 7 : 11;
  const minLum = isBrightSky ? 90 : 120;

  const tracked: Array<{ idx: number; wx: number; wy: number; source: 'tee' | 'yolo' | 'tophat' }> = [
    { idx: t0, wx: teeWx, wy: teeWy, source: 'tee' },
  ];

  let curWx = teeWx;
  let curWy = teeWy;
  let vx = 0;
  let vy = 0;
  const gravity = 0.0015;
  let prevR = 0;

  const getCands = async (i: number, roi: BBox, allowStreak: boolean) => {
    const out: Array<{ wx: number; wy: number; score: number; source: 'yolo' | 'tophat' }> = [];
    if (hasMl) {
      const rgba = await captureFrameRgba(video, times[i], mlCanvas, mlCtx, isBrightSky);
      const dets = await mlClient!.detectRoi(rgba, mlW, mlH, roi, 0.04);
      for (const d of dets) {
        if (Math.max(d.bbox.w, d.bbox.h) > 0.12) continue;
        out.push({
          wx: d.centroid.x - cumDxNorm[i],
          wy: d.centroid.y - cumDyNorm[i],
          score: d.confidence,
          source: 'yolo',
        });
      }
    }
    if (i > 0 && i < frameCount - 1) {
      const th = computeStabilizedTopHat(
        lums[i - 1],
        lums[i],
        lums[i + 1],
        w,
        h,
        (cumDxNorm[i] - cumDxNorm[i - 1]) * w,
        (cumDyNorm[i] - cumDyNorm[i - 1]) * h,
        (cumDxNorm[i] - cumDxNorm[i + 1]) * w,
        (cumDyNorm[i] - cumDyNorm[i + 1]) * h
      );
      const blobs = findTopHatBlobsInRoi(th, lums[i], w, h, roi, minDiff, minLum, allowStreak);
      for (const b of blobs) {
        out.push({
          wx: b.x - cumDxNorm[i],
          wy: b.y - cumDyNorm[i],
          score: b.score,
          source: 'tophat',
        });
      }
    }
    return out;
  };

  // Launch window (first ~0.45s from t0)
  for (let i = t0 + 1; i < frameCount && times[i] - times[t0] <= 0.45; i++) {
    const txCur = curWx + cumDxNorm[i];
    const tyCur = curWy + cumDyNorm[i];
    const roi: BBox =
      tracked.length === 1
        ? {
            x: Math.max(0, txCur - 0.10),
            y: Math.max(0, tyCur - 0.28),
            w: Math.min(1, 0.36),
            h: Math.min(1, 0.26),
          }
        : makeRoi(curWx + vx + cumDxNorm[i], curWy + vy + 0.5 * gravity + cumDyNorm[i], 0.26, 0.22);

    const cands = await getCands(i, roi, times[i] - times[t0] <= 0.25);
    const valid = cands
      .filter((c) => {
        if (c.wx < teeWx - 0.06 || c.wy >= curWy - 0.003) return false;
        const rTee = Math.hypot(c.wx - teeWx, c.wy - teeWy);
        return rTee > prevR + 0.006;
      })
      .map((c) => {
        if (tracked.length === 1) {
          const dTee = Math.hypot(c.wx - teeWx, c.wy - teeWy);
          if (dTee < 0.02 || dTee > 0.28) return null;
          return { ...c, rank: c.score + (c.source === 'yolo' ? 0.4 : 0) - 1.5 * dTee };
        }
        const dist = Math.hypot(c.wx - (curWx + vx), c.wy - (curWy + vy));
        if (dist > 0.14) return null;
        return { ...c, rank: c.score + (c.source === 'yolo' ? 0.4 : 0) + (1 - dist / 0.14) };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);

    if (valid.length > 0) {
      valid.sort((a, b) => b.rank - a.rank);
      const best = valid[0];
      const df = i - tracked[tracked.length - 1].idx;
      vx = (best.wx - curWx) / df;
      vy = (best.wy - curWy) / df;
      curWx = best.wx;
      curWy = best.wy;
      prevR = Math.hypot(curWx - teeWx, curWy - teeWy);
      tracked.push({ idx: i, wx: curWx, wy: curWy, source: best.source });
    }
  }

  // Sliding-box follow through apex & 1st bounce
  let missed = 0;
  if (tracked.length >= 2) {
    const startFollow = tracked[tracked.length - 1].idx + 1;
    for (let i = startFollow; i < frameCount; i++) {
      if (times[i] - times[t0] > 4.6) break;
      if (Math.abs(cumDxNorm[i]) > 0.45) break;

      vx *= 0.985;
      vy = vy * 0.985 + gravity;
      const predWx = curWx + vx;
      const predWy = curWy + vy;
      const px = predWx + cumDxNorm[i];
      const py = predWy + cumDyNorm[i];
      if (py > teeWy - 0.05) break;

      const boxSize = missed < 3 ? 0.25 : 0.35;
      const roi = makeRoi(px, py, boxSize, boxSize * (w / h));
      const cands = await getCands(i, roi, false);
      const gate = 0.08 + missed * 0.015;
      const near = cands.filter(
        (c) => c.wy < teeWy - 0.08 && Math.hypot(c.wx - predWx, c.wy - predWy) <= gate
      );

      if (near.length > 0) {
        near.sort(
          (a, b) =>
            (b.source === 'yolo' ? 1 : 0.45) * b.score -
            5 * Math.hypot(b.wx - predWx, b.wy - predWy) -
            ((a.source === 'yolo' ? 1 : 0.45) * a.score -
              5 * Math.hypot(a.wx - predWx, a.wy - predWy))
        );
        const best = near[0];
        vx = 0.6 * vx + 0.4 * (best.wx - curWx);
        vy = 0.6 * vy + 0.4 * (best.wy - curWy);
        curWx = best.wx;
        curWy = best.wy;
        tracked.push({ idx: i, wx: curWx, wy: curWy, source: best.source });
        missed = 0;
      } else {
        curWx = predWx;
        curWy = predWy;
        missed++;
        if (missed > 30) break;
      }

      if (i % 6 === 0) {
        onProgress(
          65 + Math.round(((i - startFollow) / Math.max(1, frameCount - startFollow)) * 30),
          'Tracking ball flight...'
        );
        await yieldToPaint();
      }
    }
  }

  // 5. First-Bounce cutoff & Carry Distance estimation
  let apexIdx = 0;
  for (let k = 1; k < tracked.length; k++) {
    if (tracked[k].wy < tracked[apexIdx].wy) apexIdx = k;
  }
  let bounceSlice = tracked.length;
  for (let k = Math.max(apexIdx + 2, 3); k < tracked.length - 1; k++) {
    const dyPrev = tracked[k].wy - tracked[k - 1].wy;
    const dyNext = tracked[k + 1].wy - tracked[k].wy;
    if (dyPrev > 0.001 && dyNext <= 0.0003) {
      bounceSlice = k + 1;
      break;
    }
  }
  const carryTracked = tracked.slice(0, bounceSlice);

  onProgress(97, 'Fitting shot tracer...');
  await yieldToPaint();
  const endIdx = carryTracked[carryTracked.length - 1].idx;

  const curveWorldPoints: Array<{ timeSec: number; wx: number; wy: number }> = [];
  if (carryTracked.length >= 2) {
    const rawWx = new Float64Array(endIdx - t0 + 1);
    const rawWy = new Float64Array(endIdx - t0 + 1);
    for (let k = 0; k < carryTracked.length - 1; k++) {
      const a = carryTracked[k];
      const b = carryTracked[k + 1];
      const span = Math.max(1, b.idx - a.idx);
      for (let f = a.idx; f <= b.idx; f++) {
        const u = (f - a.idx) / span;
        rawWx[f - t0] = a.wx + (b.wx - a.wx) * u;
        rawWy[f - t0] = a.wy + (b.wy - a.wy) * u;
      }
    }
    const len = rawWx.length;
    for (let pass = 0; pass < 4; pass++) {
      const nx = new Float64Array(rawWx);
      const ny = new Float64Array(rawWy);
      for (let j = 1; j < len - 1; j++) {
        nx[j] = 0.25 * rawWx[j - 1] + 0.5 * rawWx[j] + 0.25 * rawWx[j + 1];
        ny[j] = 0.25 * rawWy[j - 1] + 0.5 * rawWy[j] + 0.25 * rawWy[j + 1];
      }
      rawWx.set(nx);
      rawWy.set(ny);
    }
    for (let j = 0; j < len; j++) {
      curveWorldPoints.push({
        timeSec: times[t0 + j],
        wx: rawWx[j],
        wy: rawWy[j],
      });
    }
  }

  let apexPt = { x: teeWx, y: teeWy };
  for (const p of curveWorldPoints) {
    if (p.wy < apexPt.y) apexPt = { x: p.wx, y: p.wy };
  }

  const landingPt: NormalizedPoint =
    manualAnchors.landing ??
    (curveWorldPoints.length > 0
      ? {
          x: curveWorldPoints[curveWorldPoints.length - 1].wx,
          y: curveWorldPoints[curveWorldPoints.length - 1].wy,
        }
      : { x: teeWx, y: teeWy });

  const flightTimeSec = Math.max(0, times[endIdx] - times[t0]);
  let estCarryMeters: number | null =
    flightTimeSec >= 0.5 ? Math.round(36 * Math.pow(flightTimeSec, 1.15)) : null;
  const yHorizon = 0.33;
  if (estCarryMeters && landingPt.y > yHorizon + 0.02 && landingPt.y < teeWy - 0.05) {
    const dPersp = (0.52 * 9.5) / Math.max(0.02, landingPt.y - yHorizon);
    estCarryMeters = Math.round(0.55 * estCarryMeters + 0.45 * Math.min(260, dPersp));
  }

  await seekVideo(video, 0);
  onProgress(100, 'Ready');

  return {
    impactTimeSec: times[t0],
    endTimeSec: times[endIdx],
    flightTimeSec,
    estCarryMeters,
    trackedCount: carryTracked.length,
    frameTimes: times,
    cumDxNorm,
    cumDyNorm,
    curveWorldPoints,
    trackedWorldBoxes: carryTracked.map((o) => ({
      timeSec: times[o.idx],
      wx: o.wx,
      wy: o.wy,
      source: o.source,
    })),
    impactNorm: { x: teeWx, y: teeWy },
    apexNorm: apexPt,
    landingNorm: landingPt,
  };
}
