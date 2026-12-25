import type { DebugFrameSnapshot } from '../cv/types.ts';
import { normToCanvas, type VideoDisplayRect } from './tracerRenderer.ts';

let maskCanvas: HTMLCanvasElement | null = null;
let maskCtx: CanvasRenderingContext2D | null = null;
let maskImageData: ImageData | null = null;

/**
 * Draws raw motion mask, accepted/rejected blobs, ML ROI, Kalman search gate,
 * velocity vector, and state readout on top of the video canvas.
 */
export function renderDebugOverlay(
  ctx: CanvasRenderingContext2D,
  rect: VideoDisplayRect,
  debug: DebugFrameSnapshot | null
): void {
  if (!debug) return;

  // 1. Motion mask overlay
  if (debug.motionMask && debug.maskWidth > 0 && debug.maskHeight > 0) {
    if (!maskCanvas) {
      maskCanvas = document.createElement('canvas');
      maskCtx = maskCanvas.getContext('2d');
    }
    if (maskCanvas.width !== debug.maskWidth || maskCanvas.height !== debug.maskHeight) {
      maskCanvas.width = debug.maskWidth;
      maskCanvas.height = debug.maskHeight;
      maskImageData = maskCtx!.createImageData(debug.maskWidth, debug.maskHeight);
    }
    if (maskCtx && maskImageData) {
      const px = maskImageData.data;
      const mask = debug.motionMask;
      for (let i = 0, p = 0; i < mask.length; i++, p += 4) {
        if (mask[i] === 1) {
          px[p] = 56;
          px[p + 1] = 189;
          px[p + 2] = 248;
          px[p + 3] = 140;
        } else {
          px[p + 3] = 0;
        }
      }
      maskCtx.putImageData(maskImageData, 0, 0);
      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(maskCanvas, rect.x, rect.y, rect.w, rect.h);
      ctx.restore();
    }
  }

  ctx.save();

  // 2. Dynamic ML ROI box (cyan dashed)
  if (debug.recommendedRoi) {
    const r = debug.recommendedRoi;
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.75)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(
      rect.x + r.x * rect.w,
      rect.y + r.y * rect.h,
      r.w * rect.w,
      r.h * rect.h
    );
    ctx.setLineDash([]);
  }

  // 3. Rejected blobs (amber)
  ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
  for (const b of debug.rejectedBlobs.slice(0, 12)) {
    const bx = rect.x + b.bbox.x * rect.w;
    const by = rect.y + b.bbox.y * rect.h;
    const bw = Math.max(4, b.bbox.w * rect.w);
    const bh = Math.max(4, b.bbox.h * rect.h);
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.7)';
    ctx.strokeRect(bx, by, bw, bh);
  }

  // 4. Accepted blobs (neon green)
  for (const b of debug.acceptedBlobs) {
    const c = normToCanvas(b.centroid, rect);
    ctx.strokeStyle = '#4ade80';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(c.x, c.y, 9, 0, Math.PI * 2);
    ctx.stroke();
  }

  // 5. ML detections (magenta)
  for (const d of debug.mlDetections) {
    ctx.strokeStyle = '#e879f9';
    ctx.lineWidth = 2;
    ctx.strokeRect(
      rect.x + d.bbox.x * rect.w,
      rect.y + d.bbox.y * rect.h,
      d.bbox.w * rect.w,
      d.bbox.h * rect.h
    );
    ctx.fillStyle = '#e879f9';
    ctx.fillText(
      `ML ${(d.confidence * 100).toFixed(0)}%`,
      rect.x + d.bbox.x * rect.w,
      rect.y + d.bbox.y * rect.h - 4
    );
  }

  // 6. Kalman search gate + velocity vector
  if (debug.kalman) {
    const k = debug.kalman;
    const kp = normToCanvas({ x: k.x, y: k.y }, rect);
    const gatePx = k.gateRadius * Math.min(rect.w, rect.h);

    ctx.strokeStyle = 'rgba(249, 115, 22, 0.9)';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(kp.x, kp.y, gatePx, 0, Math.PI * 2);
    ctx.stroke();

    // Velocity vector
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(kp.x, kp.y);
    ctx.lineTo(kp.x + k.vx * rect.w * 0.12, kp.y + k.vy * rect.h * 0.12);
    ctx.stroke();
  }

  // 7. Compact telemetry box
  const lines = [
    `STATE: ${debug.trackerState}${debug.cameraShake ? ' [SHAKE]' : ''}`,
    `OBS: ${debug.observationCount} (inliers: ${debug.inlierCount})`,
    `BLOBS: +${debug.acceptedBlobs.length} / -${debug.rejectedBlobs.length}`,
  ];
  if (debug.kalman) {
    lines.push(
      `KALMAN: (${debug.kalman.x.toFixed(2)}, ${debug.kalman.y.toFixed(2)}) v=(${debug.kalman.vx.toFixed(2)}, ${debug.kalman.vy.toFixed(2)})`
    );
  }

  const boxW = 248;
  const boxH = lines.length * 15 + 14;
  const bx = rect.x + 12;
  const by = rect.y + 68;

  ctx.fillStyle = 'rgba(8, 12, 18, 0.78)';
  ctx.fillRect(bx, by, boxW, boxH);
  ctx.fillStyle = '#e2e8f0';
  lines.forEach((line, idx) => {
    ctx.fillText(line, bx + 8, by + 17 + idx * 15);
  });

  ctx.restore();
}
