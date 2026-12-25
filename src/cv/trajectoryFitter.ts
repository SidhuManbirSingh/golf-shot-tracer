import type {
  ManualAnchors,
  NormalizedPoint,
  TrackObservation,
  TrajectoryCurve,
} from './types.ts';

interface Poly2 {
  c0: number;
  c1: number;
  c2: number;
}

/**
 * Solve 3x3 linear system A * x = b via Gaussian elimination with partial pivoting.
 */
function solve3x3(A: number[][], b: number[]): [number, number, number] | null {
  const m = [
    [A[0][0], A[0][1], A[0][2], b[0]],
    [A[1][0], A[1][1], A[1][2], b[1]],
    [A[2][0], A[2][1], A[2][2], b[2]],
  ];

  for (let col = 0; col < 3; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(m[col][col]);
    for (let r = col + 1; r < 3; r++) {
      const v = Math.abs(m[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-10) return null;
    if (pivotRow !== col) {
      const tmp = m[col];
      m[col] = m[pivotRow];
      m[pivotRow] = tmp;
    }
    for (let r = col + 1; r < 3; r++) {
      const factor = m[r][col] / m[col][col];
      for (let c = col; c < 4; c++) {
        m[r][c] -= factor * m[col][c];
      }
    }
  }

  const x2 = m[2][3] / m[2][2];
  const x1 = (m[1][3] - m[1][2] * x2) / m[1][1];
  const x0 = (m[0][3] - m[0][1] * x1 - m[0][2] * x2) / m[0][0];
  return [x0, x1, x2];
}

function fitQuadratic(ts: number[], vs: number[], ridge = 1e-4): Poly2 | null {
  if (ts.length < 3) return null;
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
  let b0 = 0, b1 = 0, b2 = 0;

  for (let i = 0; i < ts.length; i++) {
    const t = ts[i];
    const t2 = t * t;
    const v = vs[i];
    s0 += 1;
    s1 += t;
    s2 += t2;
    s3 += t2 * t;
    s4 += t2 * t2;
    b0 += v;
    b1 += t * v;
    b2 += t2 * v;
  }

  const sol = solve3x3(
    [
      [s0 + ridge, s1, s2],
      [s1, s2 + ridge, s3],
      [s2, s3, s4 + ridge],
    ],
    [b0, b1, b2]
  );
  if (!sol) return null;
  return { c0: sol[0], c1: sol[1], c2: sol[2] };
}

function evalPoly(p: Poly2, t: number): number {
  return p.c0 + p.c1 * t + p.c2 * t * t;
}

/**
 * Fits a smooth parabolic shot-tracer arc using RANSAC over tracked observations,
 * seamlessly snapping to manual Impact / Apex / Landing anchors when provided.
 */
export function fitShotTrajectory(
  observations: TrackObservation[],
  anchors: ManualAnchors
): TrajectoryCurve | null {
  const hasImpact = anchors.impact !== null;
  const hasLanding = anchors.landing !== null;

  // Case 1: Manual / Hybrid anchor snapping when both impact & landing are set
  if (hasImpact && hasLanding && observations.length < 5) {
    const p0 = anchors.impact!;
    const p2 = anchors.landing!;
    const dx = p2.x - p0.x;
    const dy = p2.y - p0.y;
    const span = Math.hypot(dx, dy);

    const apex: NormalizedPoint =
      anchors.apex ?? {
        x: p0.x + dx * 0.48,
        y: Math.max(0.06, Math.min(p0.y, p2.y) - Math.max(0.18, span * 0.48)),
      };

    const points: NormalizedPoint[] = [];
    const steps = 72;
    // Quadratic Bezier passing through p0, apex-controlled P1, p2
    const ctrlX = 2 * apex.x - 0.5 * (p0.x + p2.x);
    const ctrlY = 2 * apex.y - 0.5 * (p0.y + p2.y);

    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const omt = 1 - u;
      points.push({
        x: omt * omt * p0.x + 2 * omt * u * ctrlX + u * u * p2.x,
        y: omt * omt * p0.y + 2 * omt * u * ctrlY + u * u * p2.y,
      });
    }

    return {
      points,
      apex,
      impact: p0,
      landing: p2,
      inlierRatio: observations.length > 0 ? 1 : 0,
      flightTimeSec: Math.max(1.5, span * 5.0),
      source: observations.length > 0 ? 'hybrid' : 'manual',
    };
  }

  if (observations.length < 3) {
    return null;
  }

  const t0 = observations[0].t;
  const ts = observations.map((o) => o.t - t0);
  const xs = observations.map((o) => o.x);
  const ys = observations.map((o) => o.y);
  const n = observations.length;

  let bestInliers: number[] = [];
  let bestPx: Poly2 | null = null;
  let bestPy: Poly2 | null = null;
  const inlierThresh = 0.028;

  if (n <= 4) {
    const px = fitQuadratic(ts, xs);
    const py = fitQuadratic(ts, ys);
    if (px && py) {
      bestPx = px;
      bestPy = py;
      bestInliers = observations.map((_, idx) => idx);
    }
  } else {
    // Deterministic stride-based RANSAC triplets (no flaky Math.random in tests)
    const maxTriplets = Math.min(45, Math.floor((n * (n - 1) * (n - 2)) / 6));
    let tested = 0;
    for (let i = 0; i < n - 2 && tested < maxTriplets; i++) {
      for (let j = i + 1; j < n - 1 && tested < maxTriplets; j += Math.max(1, Math.floor(n / 6))) {
        for (let k = j + 1; k < n && tested < maxTriplets; k += Math.max(1, Math.floor(n / 6))) {
          tested++;
          const px = fitQuadratic([ts[i], ts[j], ts[k]], [xs[i], xs[j], xs[k]]);
          const py = fitQuadratic([ts[i], ts[j], ts[k]], [ys[i], ys[j], ys[k]]);
          if (!px || !py) continue;
          // Physical prior: downward acceleration in screen coordinates (c2 >= -0.05)
          if (py.c2 < -0.05) continue;

          const inliers: number[] = [];
          for (let m = 0; m < n; m++) {
            const ex = evalPoly(px, ts[m]) - xs[m];
            const ey = evalPoly(py, ts[m]) - ys[m];
            if (Math.hypot(ex, ey) <= inlierThresh) {
              inliers.push(m);
            }
          }

          if (inliers.length > bestInliers.length) {
            bestInliers = inliers;
            bestPx = px;
            bestPy = py;
          }
        }
      }
    }

    if (bestInliers.length >= 3) {
      const inTs = bestInliers.map((idx) => ts[idx]);
      const inXs = bestInliers.map((idx) => xs[idx]);
      const inYs = bestInliers.map((idx) => ys[idx]);
      const refitX = fitQuadratic(inTs, inXs);
      const refitY = fitQuadratic(inTs, inYs);
      if (refitX && refitY) {
        bestPx = refitX;
        bestPy = refitY;
      }
    }
  }

  if (!bestPx || !bestPy) return null;

  for (let i = 0; i < n; i++) {
    observations[i].isInlier = bestInliers.includes(i);
  }

  const maxT = Math.max(0.25, ts[n - 1]);
  const steps = 72;
  const points: NormalizedPoint[] = [];

  for (let i = 0; i <= steps; i++) {
    const t = (i / steps) * maxT;
    points.push({
      x: Math.max(0, Math.min(1, evalPoly(bestPx, t))),
      y: Math.max(0, Math.min(1, evalPoly(bestPy, t))),
    });
  }

  // If manual impact or landing anchors are set, blend endpoints cleanly
  if (hasImpact) {
    const p0 = anchors.impact!;
    const dx0 = p0.x - points[0].x;
    const dy0 = p0.y - points[0].y;
    for (let i = 0; i < points.length; i++) {
      const w = 1 - i / (points.length - 1);
      points[i].x += dx0 * w * w;
      points[i].y += dy0 * w * w;
    }
  }
  if (hasLanding) {
    const pEnd = anchors.landing!;
    const last = points[points.length - 1];
    const dx1 = pEnd.x - last.x;
    const dy1 = pEnd.y - last.y;
    for (let i = 0; i < points.length; i++) {
      const w = i / (points.length - 1);
      points[i].x += dx1 * w * w;
      points[i].y += dy1 * w * w;
    }
  }

  let apex = points[0];
  for (const pt of points) {
    if (pt.y < apex.y) apex = pt;
  }
  if (anchors.apex) {
    apex = anchors.apex;
  }

  return {
    points,
    apex,
    impact: points[0],
    landing: points[points.length - 1],
    inlierRatio: bestInliers.length / n,
    flightTimeSec: maxT,
    source: hasImpact || hasLanding ? 'hybrid' : 'auto',
  };
}
