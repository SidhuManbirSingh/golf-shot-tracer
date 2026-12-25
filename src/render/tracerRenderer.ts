import type { ManualAnchors, NormalizedPoint, TrajectoryCurve } from '../cv/types.ts';

export interface VideoDisplayRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * Computes the rendered rectangle of an `object-fit: contain` video inside a canvas.
 */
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

/**
 * Draws a broadcast-style glowing parabolic shot tracer + manual anchor handles.
 */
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

    // Pass 1: Wide outer broadcast bloom
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(pts[i].x, pts[i].y);
    }
    ctx.strokeStyle = color;
    ctx.globalAlpha = 0.32;
    ctx.lineWidth = 14;
    ctx.shadowColor = color;
    ctx.shadowBlur = 22;
    ctx.stroke();

    // Pass 2: Tapered colored ribbon
    ctx.shadowBlur = 10;
    ctx.globalAlpha = 0.9;
    for (let i = 1; i < pts.length; i++) {
      const u = i / (pts.length - 1);
      ctx.beginPath();
      ctx.moveTo(pts[i - 1].x, pts[i - 1].y);
      ctx.lineTo(pts[i].x, pts[i].y);
      ctx.lineWidth = 7.5 * (1 - u * 0.55);
      ctx.stroke();
    }

    // Pass 3: Crisp white core
    ctx.shadowBlur = 0;
    ctx.strokeStyle = '#ffffff';
    ctx.globalAlpha = 0.92;
    for (let i = 1; i < pts.length; i++) {
      const u = i / (pts.length - 1);
      ctx.beginPath();
      ctx.moveTo(pts[i - 1].x, pts[i - 1].y);
      ctx.lineTo(pts[i].x, pts[i].y);
      ctx.lineWidth = 2.6 * (1 - u * 0.55);
      ctx.stroke();
    }

    // Apex diamond marker
    if (progress > 0.55) {
      const apexPx = normToCanvas(curve.apex, rect);
      ctx.fillStyle = color;
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(apexPx.x, apexPx.y - 7);
      ctx.lineTo(apexPx.x + 7, apexPx.y);
      ctx.lineTo(apexPx.x, apexPx.y + 7);
      ctx.lineTo(apexPx.x - 7, apexPx.y);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    ctx.restore();
  }

  // Draw manual anchor handles (Impact, Apex, Landing)
  const drawAnchor = (
    pt: NormalizedPoint | null,
    label: string,
    accent: string
  ) => {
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

  drawAnchor(anchors.impact, 'IMPACT', '#38bdf8');
  drawAnchor(anchors.apex, 'APEX', '#facc15');
  drawAnchor(anchors.landing, 'LANDING', '#f97316');
}
