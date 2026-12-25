import type {
  ManualAnchors,
  NormalizedPoint,
  ShotAnalysisResult,
  TracerStyle,
  TrajectoryCurve,
} from '../cv/types.ts';

export interface VideoDisplayRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function computeVideoDisplayRect(
  canvasW: number,
  canvasH: number,
  videoW: number,
  videoH: number
): VideoDisplayRect {
  if (videoW <= 0 || videoH <= 0 || canvasW <= 0 || canvasH <= 0) {
    return { x: 0, y: 0, w: canvasW, h: canvasH };
  }
  const videoAspect = videoW / videoH;
  const canvasAspect = canvasW / canvasH;
  if (videoAspect > canvasAspect) {
    const w = canvasW;
    const h = canvasW / videoAspect;
    return { x: 0, y: (canvasH - h) * 0.5, w, h };
  } else {
    const h = canvasH;
    const w = canvasH * videoAspect;
    return { x: (canvasW - w) * 0.5, y: 0, w, h };
  }
}

export function normToCanvas(pt: NormalizedPoint, rect: VideoDisplayRect): { x: number; y: number } {
  return {
    x: rect.x + pt.x * rect.w,
    y: rect.y + pt.y * rect.h,
  };
}

export function canvasToNorm(
  cx: number,
  cy: number,
  rect: VideoDisplayRect
): NormalizedPoint | null {
  if (rect.w <= 0 || rect.h <= 0) return null;
  const nx = (cx - rect.x) / rect.w;
  const ny = (cy - rect.y) / rect.h;
  if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return null;
  return { x: nx, y: ny };
}

function interpolatePanOffset(
  analysis: ShotAnalysisResult,
  currentTimeSec: number
): { dx: number; dy: number } {
  const times = analysis.frameTimes;
  if (times.length === 0) return { dx: 0, dy: 0 };
  if (currentTimeSec <= times[0]) {
    return { dx: analysis.cumDxNorm[0], dy: analysis.cumDyNorm[0] };
  }
  const last = times.length - 1;
  if (currentTimeSec >= times[last]) {
    return { dx: analysis.cumDxNorm[last], dy: analysis.cumDyNorm[last] };
  }
  let lo = 0;
  let hi = last;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= currentTimeSec) lo = mid;
    else hi = mid;
  }
  const span = Math.max(1e-5, times[hi] - times[lo]);
  const u = (currentTimeSec - times[lo]) / span;
  return {
    dx: analysis.cumDxNorm[lo] + (analysis.cumDxNorm[hi] - analysis.cumDxNorm[lo]) * u,
    dy: analysis.cumDyNorm[lo] + (analysis.cumDyNorm[hi] - analysis.cumDyNorm[lo]) * u,
  };
}

/**
 * Renders the analyzed shot (stabilized world-projected glowing tracer + rucv-style red boxes)
 * synced to `currentTimeSec` during replay.
 */
export function renderAnalyzedShot(
  ctx: CanvasRenderingContext2D,
  rect: VideoDisplayRect,
  analysis: ShotAnalysisResult,
  currentTimeSec: number,
  color: string,
  style: TracerStyle
): void {
  if (currentTimeSec < analysis.impactTimeSec) return;

  const pan = interpolatePanOffset(analysis, currentTimeSec);

  // 1. Broadcast glowing line
  if (style === 'both' || style === 'line') {
    const visiblePts = analysis.curveWorldPoints
      .filter((p) => p.timeSec <= currentTimeSec)
      .map((p) => normToCanvas({ x: p.wx + pan.dx, y: p.wy + pan.dy }, rect));

    if (visiblePts.length >= 2) {
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      ctx.beginPath();
      ctx.moveTo(visiblePts[0].x, visiblePts[0].y);
      for (let i = 1; i < visiblePts.length; i++) {
        ctx.lineTo(visiblePts[i].x, visiblePts[i].y);
      }
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.34;
      ctx.lineWidth = 13;
      ctx.shadowColor = color;
      ctx.shadowBlur = 20;
      ctx.stroke();

      ctx.shadowBlur = 8;
      ctx.globalAlpha = 0.92;
      for (let i = 1; i < visiblePts.length; i++) {
        const u = i / (visiblePts.length - 1);
        ctx.beginPath();
        ctx.moveTo(visiblePts[i - 1].x, visiblePts[i - 1].y);
        ctx.lineTo(visiblePts[i].x, visiblePts[i].y);
        ctx.lineWidth = 6.8 * (1 - u * 0.5);
        ctx.stroke();
      }

      ctx.shadowBlur = 0;
      ctx.strokeStyle = '#ffffff';
      ctx.globalAlpha = 0.92;
      for (let i = 1; i < visiblePts.length; i++) {
        const u = i / (visiblePts.length - 1);
        ctx.beginPath();
        ctx.moveTo(visiblePts[i - 1].x, visiblePts[i - 1].y);
        ctx.lineTo(visiblePts[i].x, visiblePts[i].y);
        ctx.lineWidth = 2.4 * (1 - u * 0.5);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  // 2. rucv-style crisp red tracking boxes
  if (style === 'both' || style === 'boxes') {
    ctx.save();
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 2;
    const totalSpan = Math.max(0.1, analysis.endTimeSec - analysis.impactTimeSec);
    for (const box of analysis.trackedWorldBoxes) {
      if (box.timeSec > currentTimeSec) break;
      const p = normToCanvas({ x: box.wx + pan.dx, y: box.wy + pan.dy }, rect);
      const u = (box.timeSec - analysis.impactTimeSec) / totalSpan;
      const half = Math.max(3.5, 8 - 4 * u);
      ctx.strokeRect(p.x - half, p.y - half, half * 2, half * 2);
    }
    ctx.restore();
  }

  // 3. First-Bounce landing reticle
  if (currentTimeSec >= analysis.endTimeSec && analysis.curveWorldPoints.length >= 2) {
    const lastPt = analysis.curveWorldPoints[analysis.curveWorldPoints.length - 1];
    const bp = normToCanvas({ x: lastPt.wx + pan.dx, y: lastPt.wy + pan.dy }, rect);
    ctx.save();
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(bp.x, bp.y, 10, 0, Math.PI * 2);
    ctx.stroke();
    ctx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.fillStyle = '#38bdf8';
    ctx.textAlign = 'center';
    ctx.fillText('1ST BOUNCE', bp.x, bp.y + 22);
    ctx.restore();
  }
}

export function renderShotTracer(
  ctx: CanvasRenderingContext2D,
  rect: VideoDisplayRect,
  curve: TrajectoryCurve | null,
  anchors: ManualAnchors,
  color: string,
  progress = 1
): void {
  if (curve && curve.points.length >= 2) {
    const maxIdx = Math.max(
      2,
      Math.min(curve.points.length, Math.round(curve.points.length * progress))
    );
    const pts = curve.points.slice(0, maxIdx).map((p) => normToCanvas(p, rect));

    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i].x, pts[i].y);
    }
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.32;
    ctx.lineWidth = 13;
    ctx.shadowColor = color;
    ctx.shadowBlur = 20;
    ctx.stroke();

    ctx.shadowBlur = 8;
    ctx.globalAlpha = 0.9;
    for (let i = 1; i < pts.length; i++) {
      const u = i / (pts.length - 1);
      ctx.beginPath();
      ctx.moveTo(pts[i - 1].x, pts[i - 1].y);
      ctx.lineTo(pts[i].x, pts[i].y);
      ctx.lineWidth = 7 * (1 - u * 0.55);
      ctx.stroke();
    }

    ctx.shadowBlur = 0;
    ctx.strokeStyle = '#ffffff';
    ctx.globalAlpha = 0.92;
    for (let i = 1; i < pts.length; i++) {
      const u = i / (pts.length - 1);
      ctx.beginPath();
      ctx.moveTo(pts[i - 1].x, pts[i - 1].y);
      ctx.lineTo(pts[i].x, pts[i].y);
      ctx.lineWidth = 2.5 * (1 - u * 0.55);
      ctx.stroke();
    }
    ctx.restore();
  }

  const drawAnchor = (pt: NormalizedPoint | null, label: string, accent: string) => {
    if (!pt) return;
    const p = normToCanvas(pt, rect);
    ctx.save();
    ctx.beginPath();
    ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(8, 12, 18, 0.72)';
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = accent;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff';
    ctx.fill();

    ctx.font = '600 11px -apple-system, BlinkMacSystemFont, sans-serif';
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'center';
    ctx.fillText(label, p.x, p.y - 15);
    ctx.restore();
  };

  drawAnchor(anchors.impact, 'TEE', '#38bdf8');
  drawAnchor(anchors.apex, 'APEX', '#facc15');
  drawAnchor(anchors.landing, 'LANDING', '#f97316');
}
