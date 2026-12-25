function sampleBilinear(img: Uint8Array | Float32Array, w: number, h: number, x: number, y: number): number {
  const x0 = Math.max(0, Math.min(w - 2, Math.floor(x)));
  const y0 = Math.max(0, Math.min(h - 2, Math.floor(y)));
  const fx = Math.max(0, Math.min(1, x - x0));
  const fy = Math.max(0, Math.min(1, y - y0));

  const i00 = y0 * w + x0;
  const i10 = i00 + 1;
  const i01 = i00 + w;
  const i11 = i01 + 1;

  return (
    img[i00] * (1 - fx) * (1 - fy) +
    img[i10] * fx * (1 - fy) +
    img[i01] * (1 - fx) * fy +
    img[i11] * fx * fy
  );
}

function downsampleHalf(src: Uint8Array, w: number, h: number): { data: Uint8Array; w: number; h: number } {
  const nw = Math.max(16, w >> 1);
  const nh = Math.max(16, h >> 1);
  const out = new Uint8Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy = y << 1;
    const r0 = sy * w;
    const r1 = Math.min(h - 1, sy + 1) * w;
    const outRow = y * nw;
    for (let x = 0; x < nw; x++) {
      const sx = x << 1;
      const sx1 = Math.min(w - 1, sx + 1);
      out[outRow + x] = (src[r0 + sx] + src[r0 + sx1] + src[r1 + sx] + src[r1 + sx1]) >> 2;
    }
  }
  return { data: out, w: nw, h: nh };
}

interface Corner {
  x: number;
  y: number;
  score: number;
}

/**
 * Detects strong background corners in the upper/right range region (avoiding golfer).
 */
function detectBackgroundCorners(lum: Uint8Array, w: number, h: number, maxCorners = 72): Corner[] {
  const yStart = Math.max(4, Math.floor(h * 0.12));
  const yEnd = Math.min(h - 5, Math.floor(h * 0.58));
  const xStart = 4;
  const xEnd = w - 5;

  const cands: Corner[] = [];
  for (let y = yStart; y < yEnd; y += 3) {
    for (let x = xStart; x < xEnd; x += 3) {
      // Exclude lower-left golfer zone
      if (x < w * 0.45 && y > h * 0.30) continue;

      let gxx = 0;
      let gyy = 0;
      let gxy = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const row = (y + dy) * w;
        const rowUp = (y + dy - 1) * w;
        const rowDn = (y + dy + 1) * w;
        for (let dx = -2; dx <= 2; dx++) {
          const idx = row + x + dx;
          const ix = (lum[idx + 1] - lum[idx - 1]) * 0.5;
          const iy = (lum[rowDn + x + dx] - lum[rowUp + x + dx]) * 0.5;
          gxx += ix * ix;
          gyy += iy * iy;
          gxy += ix * iy;
        }
      }
      // Shi-Tomasi minimum eigenvalue approximation
      const trace = gxx + gyy;
      const det = gxx * gyy - gxy * gxy;
      const disc = Math.sqrt(Math.max(0, trace * trace - 4 * det));
      const minEig = 0.5 * (trace - disc);
      if (minEig > 45) {
        cands.push({ x, y, score: minEig });
      }
    }
  }

  cands.sort((a, b) => b.score - a.score);
  const selected: Corner[] = [];
  const minDistSq = 12 * 12;
  for (const c of cands) {
    if (selected.every((s) => (s.x - c.x) * (s.x - c.x) + (s.y - c.y) * (s.y - c.y) >= minDistSq)) {
      selected.push(c);
      if (selected.length >= maxCorners) break;
    }
  }
  return selected;
}

function lkTrackSingleLevel(
  prev: Uint8Array,
  curr: Uint8Array,
  w: number,
  h: number,
  px: number,
  py: number,
  initDx: number,
  initDy: number
): { dx: number; dy: number; ok: boolean } {
  const half = 3;
  let gxx = 0;
  let gyy = 0;
  let gxy = 0;
  const ixBuf: number[] = [];
  const iyBuf: number[] = [];
  const pVals: number[] = [];

  if (px < half + 1 || px >= w - half - 1 || py < half + 1 || py >= h - half - 1) {
    return { dx: initDx, dy: initDy, ok: false };
  }

  for (let wy = -half; wy <= half; wy++) {
    for (let wx = -half; wx <= half; wx++) {
      const sx = px + wx;
      const sy = py + wy;
      const ix = (sampleBilinear(prev, w, h, sx + 1, sy) - sampleBilinear(prev, w, h, sx - 1, sy)) * 0.5;
      const iy = (sampleBilinear(prev, w, h, sx, sy + 1) - sampleBilinear(prev, w, h, sx, sy - 1)) * 0.5;
      ixBuf.push(ix);
      iyBuf.push(iy);
      pVals.push(sampleBilinear(prev, w, h, sx, sy));
      gxx += ix * ix;
      gyy += iy * iy;
      gxy += ix * iy;
    }
  }

  const det = gxx * gyy - gxy * gxy;
  if (det < 1e-3) return { dx: initDx, dy: initDy, ok: false };

  let dx = initDx;
  let dy = initDy;

  for (let iter = 0; iter < 5; iter++) {
    const cx = px + dx;
    const cy = py + dy;
    if (cx < half + 1 || cx >= w - half - 1 || cy < half + 1 || cy >= h - half - 1) {
      return { dx, dy, ok: false };
    }
    let bx = 0;
    let by = 0;
    let k = 0;
    for (let wy = -half; wy <= half; wy++) {
      for (let wx = -half; wx <= half; wx++) {
        const it = sampleBilinear(curr, w, h, cx + wx, cy + wy) - pVals[k];
        bx += it * ixBuf[k];
        by += it * iyBuf[k];
        k++;
      }
    }
    const stepX = -(gyy * bx - gxy * by) / det;
    const stepY = -(-gxy * bx + gxx * by) / det;
    dx += stepX;
    dy += stepY;
    if (stepX * stepX + stepY * stepY < 0.0025) break;
  }

  return { dx, dy, ok: true };
}

/**
 * Estimates sub-pixel frame-to-frame camera translation (dx, dy) via 2-level Pyramidal LK + RANSAC consensus.
 */
export function estimateSubpixelShiftLK(
  prev: Uint8Array,
  curr: Uint8Array,
  w: number,
  h: number
): { dx: number; dy: number } {
  const corners = detectBackgroundCorners(prev, w, h, 72);
  if (corners.length < 4) return { dx: 0, dy: 0 };

  const prevHalf = downsampleHalf(prev, w, h);
  const currHalf = downsampleHalf(curr, w, h);

  const dxs: number[] = [];
  const dys: number[] = [];

  for (const c of corners) {
    const lvl1 = lkTrackSingleLevel(prevHalf.data, currHalf.data, prevHalf.w, prevHalf.h, c.x * 0.5, c.y * 0.5, 0, 0);
    if (!lvl1.ok) continue;

    const fwd = lkTrackSingleLevel(prev, curr, w, h, c.x, c.y, lvl1.dx * 2, lvl1.dy * 2);
    if (!fwd.ok) continue;

    // Forward-backward consistency check (< 1.5 px)
    const bwd = lkTrackSingleLevel(curr, prev, w, h, c.x + fwd.dx, c.y + fwd.dy, -fwd.dx, -fwd.dy);
    if (!bwd.ok) continue;
    if (Math.hypot(fwd.dx + bwd.dx, fwd.dy + bwd.dy) > 1.5) continue;

    dxs.push(fwd.dx);
    dys.push(fwd.dy);
  }

  if (dxs.length < 3) return { dx: 0, dy: 0 };

  // RANSAC median consensus (inlierThresh = 1.6 px)
  let bestCount = -1;
  let bestDx = 0;
  let bestDy = 0;
  for (let i = 0; i < dxs.length; i++) {
    const cx = dxs[i];
    const cy = dys[i];
    let cnt = 0;
    let sx = 0;
    let sy = 0;
    for (let j = 0; j < dxs.length; j++) {
      if (Math.hypot(dxs[j] - cx, dys[j] - cy) <= 1.6) {
        cnt++;
        sx += dxs[j];
        sy += dys[j];
      }
    }
    if (cnt > bestCount) {
      bestCount = cnt;
      bestDx = sx / cnt;
      bestDy = sy / cnt;
    }
  }

  return { dx: bestDx, dy: bestDy };
}

/**
 * Computes cumulative normalized world-to-frame camera pan offsets across all frames.
 */
export function computeCameraStabilization(
  lums: Uint8Array[],
  w: number,
  h: number
): { cumDxNorm: number[]; cumDyNorm: number[] } {
  const n = lums.length;
  const cumDxNorm = new Array<number>(n).fill(0);
  const cumDyNorm = new Array<number>(n).fill(0);

  for (let i = 1; i < n; i++) {
    const { dx, dy } = estimateSubpixelShiftLK(lums[i - 1], lums[i], w, h);
    cumDxNorm[i] = cumDxNorm[i - 1] + dx / w;
    cumDyNorm[i] = cumDyNorm[i - 1] + dy / h;
  }

  return { cumDxNorm, cumDyNorm };
}
