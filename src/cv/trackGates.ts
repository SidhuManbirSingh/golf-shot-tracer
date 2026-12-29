import type { FailureReason, Handedness, NormalizedPoint } from './types.ts';

export interface GateTrackPoint {
  t: number;
  x: number;
  y: number;
  radiusNorm?: number;
}

export type TrackGateRejectReason =
  | 'too_short'
  | 'wrong_direction'
  | 'vertical_backswing'
  | 'insufficient_displacement'
  | 'clubhead_hover_or_size';

export interface TrackGateEvaluation {
  accepted: boolean;
  rejectReason?: TrackGateRejectReason;
  launchAngleDeg: number;
  outwardDisp: number;
}

export interface GateOptions {
  handedness?: Handedness;
  minLinkedDetections?: number;
  minLaunchAngleDeg?: number;
  maxLaunchAngleDeg?: number;
  maxWrongDirectionNorm?: number;
  maxLateralZigZagRatio?: number;
  minVerticalFirstStepNorm?: number;
  minOutwardDisp?: number;
  maxBlobRadiusNorm?: number;
  maxHoverDisp?: number;
}

/**
 * Forward launch-wedge mask starting at the tee anchor:
 * excludes the golfer's torso/back behind the tee, roof overhang, and far bay edges.
 */
export function isInLaunchWedge(
  pt: NormalizedPoint,
  tee: NormalizedPoint,
  handedness: Handedness = 'right'
): boolean {
  if (pt.y < 0.03 || pt.y > 0.96 || pt.x < 0.03 || pt.x > 0.97) return false;
  // Exclude points behind the golfer's back/hip edge
  if (handedness === 'right' && pt.x < tee.x - 0.07) return false;
  if (handedness === 'left' && pt.x > tee.x + 0.07) return false;
  // Exclude points significantly below the tee mat plane
  if (pt.y > tee.y + 0.04) return false;
  return true;
}

/**
 * Evaluates a candidate ball track against handedness, launch-angle envelope,
 * monotonic outward displacement, and anti-clubhead hover/size gates.
 */
export function evaluateCandidateTrack(
  points: GateTrackPoint[],
  tee: NormalizedPoint,
  opts: GateOptions = {}
): TrackGateEvaluation {
  const handedness = opts.handedness ?? 'right';
  const minLinked = opts.minLinkedDetections ?? 4;
  const minAngle = opts.minLaunchAngleDeg ?? 6;
  const maxAngle = opts.maxLaunchAngleDeg ?? 89;
  const maxWrongDir = opts.maxWrongDirectionNorm ?? 0.14;
  const maxZigZag = opts.maxLateralZigZagRatio ?? 1.65;
  const minVertStep = opts.minVerticalFirstStepNorm ?? 0.045;
  const minOutward = opts.minOutwardDisp ?? 0.05;
  const maxRadius = opts.maxBlobRadiusNorm ?? 0.06;
  const maxHover = opts.maxHoverDisp ?? 0.012;

  if (points.length < minLinked) {
    return {
      accepted: false,
      rejectReason: 'too_short',
      launchAngleDeg: 0,
      outwardDisp: 0,
    };
  }

  const first = points[0];
  const last = points[points.length - 1];
  const dxTotal = last.x - tee.x;
  const dyUp = tee.y - last.y;
  const outwardDisp = Math.hypot(dxTotal, dyUp);

  // Handedness / forward wedge check
  if (handedness === 'right' && dxTotal < -maxWrongDir) {
    return {
      accepted: false,
      rejectReason: 'wrong_direction',
      launchAngleDeg: 90,
      outwardDisp,
    };
  }
  if (handedness === 'left' && dxTotal > maxWrongDir) {
    return {
      accepted: false,
      rejectReason: 'wrong_direction',
      launchAngleDeg: 90,
      outwardDisp,
    };
  }

  // Reject horizontal zig-zags typical of golfer torso / clubhead motion
  let xPath = 0;
  for (let i = 1; i < points.length; i++) {
    xPath += Math.abs(points[i].x - points[i - 1].x);
  }
  const netX = Math.abs(last.x - first.x);
  if (points.length >= 4 && xPath > Math.max(0.045, maxZigZag * netX)) {
    return {
      accepted: false,
      rejectReason: 'vertical_backswing',
      launchAngleDeg: 88,
      outwardDisp,
    };
  }

  // Launch angle relative to horizontal outward direction
  const early = points[Math.min(points.length - 1, 2)];
  const dxEarly = Math.abs(early.x - first.x);
  const dyEarly = first.y - early.y;
  const launchAngleDeg =
    dyEarly <= 0
      ? 0
      : (Math.atan2(dyEarly, Math.max(0.002, dxEarly)) * 180) / Math.PI;

  // Reject near-vertical backswing arcs (e.g. >89 deg or slow hip/clubhead start)
  if (launchAngleDeg > maxAngle) {
    return {
      accepted: false,
      rejectReason: 'vertical_backswing',
      launchAngleDeg,
      outwardDisp,
    };
  }
  if (launchAngleDeg > 74 && tee.y - points[1].y < minVertStep) {
    return {
      accepted: false,
      rejectReason: 'vertical_backswing',
      launchAngleDeg,
      outwardDisp,
    };
  }
  if (launchAngleDeg < minAngle && dyUp < 0.03) {
    return {
      accepted: false,
      rejectReason: 'insufficient_displacement',
      launchAngleDeg,
      outwardDisp,
    };
  }

  if (outwardDisp < minOutward || dyUp < 0.03) {
    return {
      accepted: false,
      rejectReason: 'insufficient_displacement',
      launchAngleDeg,
      outwardDisp,
    };
  }

  // Anti-clubhead hover / oversized blob gate
  const hasOversizedBlob = points.some((p) => (p.radiusNorm ?? 0) > maxRadius);
  if (hasOversizedBlob) {
    return {
      accepted: false,
      rejectReason: 'clubhead_hover_or_size',
      launchAngleDeg,
      outwardDisp,
    };
  }

  if (points.length >= 4) {
    const tailA = points[points.length - 3];
    const tailB = points[points.length - 1];
    const tailMove = Math.hypot(tailB.x - tailA.x, tailB.y - tailA.y);
    if (tailMove < maxHover && outwardDisp < 0.16) {
      return {
        accepted: false,
        rejectReason: 'clubhead_hover_or_size',
        launchAngleDeg,
        outwardDisp,
      };
    }
  }

  return {
    accepted: true,
    launchAngleDeg,
    outwardDisp,
  };
}

/**
 * Computes 3-frame stabilized achromatic white RGB delta:
 * - Emphasizes white objects where dR ≈ dG ≈ dB (`min(dR, dG, dB)`) with low RGB saturation
 * - Adds dual-polarity `bg - frame` / `abs(bg - frame)` where background >= 175 (overcast white sky)
 */
export function computeAchromaticDelta(
  prevRgba: Uint8ClampedArray,
  currRgba: Uint8ClampedArray,
  nextRgba: Uint8ClampedArray,
  w: number,
  h: number,
  dxPrev: number,
  dyPrev: number,
  dxNext: number,
  dyNext: number,
  maxSatDiff = 55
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
      const ci = (row + x) * 4;
      const pi = (rowP + xp) * 4;
      const ni = (rowN + xn) * 4;

      const r = currRgba[ci];
      const g = currRgba[ci + 1];
      const b = currRgba[ci + 2];
      const sat = Math.max(r, g, b) - Math.min(r, g, b);

      const dr = r - Math.max(prevRgba[pi], nextRgba[ni]);
      const dg = g - Math.max(prevRgba[pi + 1], nextRgba[ni + 1]);
      const db = b - Math.max(prevRgba[pi + 2], nextRgba[ni + 2]);
      const whiteDelta = Math.min(dr, dg, db);

      const bgMinLum =
        (Math.min(prevRgba[pi], nextRgba[ni]) +
          Math.min(prevRgba[pi + 1], nextRgba[ni + 1]) +
          Math.min(prevRgba[pi + 2], nextRgba[ni + 2])) /
        3;

      if (bgMinLum >= 175) {
        const darkR = Math.min(prevRgba[pi], nextRgba[ni]) - r;
        const darkG = Math.min(prevRgba[pi + 1], nextRgba[ni + 1]) - g;
        const darkB = Math.min(prevRgba[pi + 2], nextRgba[ni + 2]) - b;
        const darkAchrom = Math.min(darkR, darkG, darkB);
        const best = Math.max(darkAchrom, sat <= maxSatDiff ? whiteDelta : 0);
        out[row + x] = best > 0 ? Math.min(255, best) : 0;
      } else if (sat <= maxSatDiff && whiteDelta > 0) {
        out[row + x] = Math.min(255, whiteDelta);
      }
    }
  }
  return out;
}

export function classifyFailureReason(opts: {
  skyClippedPct: number;
  rejectedTrackCount: number;
  hadAudioImpact: boolean;
}): { reason: FailureReason; message: string } {
  if (opts.skyClippedPct >= 45) {
    return {
      reason: 'sky_overexposed',
      message: `No ball detected — Sky overexposed / clipped (${Math.round(opts.skyClippedPct)}% white sky). Tap Tee + Landing to draw manually.`,
    };
  }
  if (opts.rejectedTrackCount > 0) {
    return {
      reason: 'filtered_backswing',
      message: 'No ball detected — Filtered out backswing / clubhead motion.',
    };
  }
  if (!opts.hadAudioImpact) {
    return {
      reason: 'no_audio_impact',
      message: 'No ball detected — No audio impact detected and low visual contrast past tee.',
    };
  }
  return {
    reason: 'low_contrast',
    message: 'No ball detected — Low contrast past tee.',
  };
}
