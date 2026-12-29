import { describe, expect, it } from 'vitest';
import { BlobFilter } from '../blobFilter.ts';
import { KalmanFilter2D } from '../kalmanFilter.ts';
import { computeStabilizedTopHat, resolveTeePosition, validateClipDuration } from '../shotAnalyzer.ts';
import { computeCameraStabilization } from '../stabilizer.ts';
import {
  classifyFailureReason,
  computeAchromaticDelta,
  evaluateCandidateTrack,
} from '../trackGates.ts';
import { fitShotTrajectory } from '../trajectoryFitter.ts';
import type { TrackObservation } from '../types.ts';

describe('KalmanFilter2D', () => {
  it('tracks a parabolic golf trajectory and coasts across missed frames', () => {
    const kf = new KalmanFilter2D();
    const dt = 1 / 60;
    const x0 = 0.2;
    const y0 = 0.8;
    const vx0 = 0.35;
    const vy0 = -0.9;
    const g = 0.55;

    kf.init(x0, y0, vx0, vy0, g);

    for (let i = 1; i <= 30; i++) {
      const t = i * dt;
      const trueX = x0 + vx0 * t;
      const trueY = y0 + vy0 * t + 0.5 * g * t * t;

      kf.predict(dt);
      if (i < 12 || i > 16) {
        kf.update(trueX, trueY, 0.0002);
      }
    }

    const st = kf.getState();
    const tEnd = 30 * dt;
    expect(Math.abs(st.x - (x0 + vx0 * tEnd))).toBeLessThan(0.03);
    expect(Math.abs(st.y - (y0 + vy0 * tEnd + 0.5 * g * tEnd * tEnd))).toBeLessThan(0.03);
  });
});

describe('fitShotTrajectory', () => {
  it('rejects wild outlier observations via RANSAC', () => {
    const obs: TrackObservation[] = [];
    for (let i = 0; i < 16; i++) {
      const t = i * 0.05;
      obs.push({
        t,
        x: 0.2 + 0.45 * t,
        y: 0.82 - 1.1 * t + 0.75 * t * t,
        source: 'classical',
        confidence: 0.9,
      });
    }
    obs[4].y = 0.1;
    obs[9].x = 0.95;
    obs[12].y = 0.95;
    obs[14].x = 0.05;

    const curve = fitShotTrajectory(obs, {
      impact: null,
      apex: null,
      landing: null,
    });

    expect(curve).not.toBeNull();
    expect(curve!.inlierRatio).toBeGreaterThan(0.65);
    expect(curve!.apex.y).toBeLessThan(curve!.impact.y);
  });

  it('snaps a clean manual arc when impact and landing anchors are provided', () => {
    const curve = fitShotTrajectory([], {
      impact: { x: 0.2, y: 0.85 },
      apex: null,
      landing: { x: 0.8, y: 0.65 },
    });

    expect(curve).not.toBeNull();
    expect(curve!.source).toBe('manual');
    expect(curve!.points[0].x).toBeCloseTo(0.2, 3);
    expect(curve!.points[curve!.points.length - 1].x).toBeCloseTo(0.8, 3);
  });
});

describe('BlobFilter', () => {
  it('accepts a small bright circular ball and rejects large clutter', () => {
    const w = 120;
    const h = 90;
    const mask = new Uint8Array(w * h);
    const lum = new Uint8Array(w * h);
    lum.fill(60);

    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const idx = (30 + dy) * w + (40 + dx);
        mask[idx] = 1;
        lum[idx] = 240;
      }
    }

    for (let dy = 0; dy < 12; dy++) {
      for (let dx = 0; dx < 12; dx++) {
        const idx = (60 + dy) * w + (80 + dx);
        mask[idx] = 1;
        lum[idx] = 230;
      }
    }

    const filter = new BlobFilter();
    const res = filter.filter(mask, lum, w, h, {
      sensitivity: 50,
      framesSinceLaunch: 2,
      impactAnchor: null,
    });

    expect(res.accepted.length).toBe(1);
    expect(res.accepted[0].centroid.x).toBeCloseTo(40.5 / w, 2);
    expect(res.rejected.some((r) => r.rejectReason === 'area_too_large')).toBe(true);
  });
});

describe('shotAnalyzer helpers', () => {
  it('enforces the 15-second clip duration guard', () => {
    expect(validateClipDuration(4.5)).toBeNull();
    expect(validateClipDuration(15.0)).toBeNull();
    expect(validateClipDuration(18.0)).toMatch(/15 seconds/i);
  });

  it('isolates moving bright ball while canceling static background balls in stabilized top-hat', () => {
    const w = 32;
    const h = 32;
    const prev = new Uint8Array(w * h).fill(40);
    const curr = new Uint8Array(w * h).fill(40);
    const next = new Uint8Array(w * h).fill(40);

    // Static range ball at (8, 8) across all 3 frames
    prev[8 * w + 8] = 220;
    curr[8 * w + 8] = 220;
    next[8 * w + 8] = 220;

    // Moving airborne ball at (20, 14) only in curr
    curr[14 * w + 20] = 240;

    const th = computeStabilizedTopHat(prev, curr, next, w, h, 0, 0, 0, 0);
    expect(th[8 * w + 8]).toBe(0);
    expect(th[14 * w + 20]).toBe(200);
  });

  it('detects dark ball silhouettes against bright white overcast sky', () => {
    const w = 32;
    const h = 32;
    const prev = new Uint8Array(w * h).fill(225);
    const curr = new Uint8Array(w * h).fill(225);
    const next = new Uint8Array(w * h).fill(225);

    // Moving ball silhouette (darker than white sky) at (15, 10)
    curr[10 * w + 15] = 175;

    const th = computeStabilizedTopHat(prev, curr, next, w, h, 0, 0, 0, 0);
    expect(th[10 * w + 15]).toBe(50);
    expect(th[2 * w + 2]).toBe(0);
  });

  it('ignores stray sky tee taps and snaps mat taps to nearest non-tray ball', () => {
    const clusters = [
      { wx: 0.62, wy: 0.80, count: 8, persist: 0.9 }, // persistent tray ball
      { wx: 0.56, wy: 0.84, count: 6, persist: 0.0 }, // true tee ball
    ];

    // Sky tap ignored -> falls back to vanished tee ball
    expect(resolveTeePosition({ x: 0.5, y: 0.2 }, clusters)).toEqual({
      wx: 0.56,
      wy: 0.84,
    });

    // Near-mat tap snaps to vanished tee ball
    expect(resolveTeePosition({ x: 0.57, y: 0.83 }, clusters)).toEqual({
      wx: 0.56,
      wy: 0.84,
    });
  });

  it('recovers sub-pixel camera pan via Pyramidal LK stabilization', () => {
    const w = 120;
    const h = 120;
    const f0 = new Uint8Array(w * h);
    const f1 = new Uint8Array(w * h);

    // Textured background grid in upper half
    const tex = (x: number, y: number) =>
      Math.round(
        110 + 50 * Math.sin(x * 0.45) * Math.cos(y * 0.45) + 30 * Math.sin(x * 0.2 + y * 0.3)
      );

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        f0[y * w + x] = tex(x, y);
        f1[y * w + x] = tex(x - 4, y + 2); // shifted (+4, -2) px
      }
    }

    const { cumDxNorm, cumDyNorm } = computeCameraStabilization([f0, f1], w, h);
    expect(Math.abs(cumDxNorm[1] * w - 4)).toBeLessThan(0.8);
    expect(Math.abs(cumDyNorm[1] * h - -2)).toBeLessThan(0.8);
  });
});

describe('anti-clubhead & achromatic delta gates', () => {
  it('rejects a vertical backswing clubhead track (~3.93s–4.03s)', () => {
    const tee = { x: 0.405, y: 0.797 };
    const backswingTrack = [
      { t: 3.93, x: 0.405, y: 0.797, radiusNorm: 0.02 },
      { t: 3.96, x: 0.403, y: 0.774, radiusNorm: 0.025 },
      { t: 3.99, x: 0.441, y: 0.668, radiusNorm: 0.03 },
      { t: 4.02, x: 0.467, y: 0.564, radiusNorm: 0.03 },
      { t: 4.05, x: 0.393, y: 0.403, radiusNorm: 0.03 },
    ];
    const res = evaluateCandidateTrack(backswingTrack, tee, { handedness: 'right' });
    expect(res.accepted).toBe(false);
    expect(['vertical_backswing', 'clubhead_hover_or_size']).toContain(res.rejectReason);
  });

  it('accepts a dead-center down-the-line shot with slight draw', () => {
    const tee = { x: 0.692, y: 0.838 };
    const dtlTrack = [
      { t: 2.60, x: 0.692, y: 0.838, radiusNorm: 0.015 },
      { t: 3.00, x: 0.691, y: 0.599, radiusNorm: 0.012 },
      { t: 3.03, x: 0.675, y: 0.583, radiusNorm: 0.010 },
      { t: 3.07, x: 0.659, y: 0.531, radiusNorm: 0.009 },
      { t: 3.17, x: 0.648, y: 0.369, radiusNorm: 0.008 },
    ];
    const res = evaluateCandidateTrack(dtlTrack, tee, { handedness: 'right' });
    expect(res.accepted).toBe(true);
  });

  it('accepts a valid outward driver parabola for right and left handedness', () => {
    const rightTee = { x: 0.56, y: 0.78 };
    const rightTrack = [
      { t: 4.40, x: 0.56, y: 0.78, radiusNorm: 0.015 },
      { t: 4.43, x: 0.61, y: 0.66, radiusNorm: 0.015 },
      { t: 4.46, x: 0.66, y: 0.57, radiusNorm: 0.012 },
      { t: 4.50, x: 0.72, y: 0.51, radiusNorm: 0.010 },
      { t: 4.54, x: 0.77, y: 0.48, radiusNorm: 0.008 },
    ];
    expect(evaluateCandidateTrack(rightTrack, rightTee, { handedness: 'right' }).accepted).toBe(true);
    expect(evaluateCandidateTrack(rightTrack, rightTee, { handedness: 'left' }).accepted).toBe(false);

    const leftTee = { x: 0.44, y: 0.78 };
    const leftTrack = rightTrack.map((p) => ({ ...p, x: 1.0 - p.x }));
    expect(evaluateCandidateTrack(leftTrack, leftTee, { handedness: 'left' }).accepted).toBe(true);
  });

  it('returns sky_overexposed when sky is clipped and no track passes', () => {
    const fail = classifyFailureReason({
      skyClippedPct: 72,
      rejectedTrackCount: 1,
      hadAudioImpact: false,
    });
    expect(fail.reason).toBe('sky_overexposed');
    expect(fail.message).toMatch(/overexposed|clipped/i);
  });

  it('accepts achromatic white ball delta and rejects bright yellow moving distractors', () => {
    const w = 16;
    const h = 16;
    const makeRgba = () => {
      const a = new Uint8ClampedArray(w * h * 4);
      for (let i = 0; i < w * h; i++) {
        a[i * 4] = 30;
        a[i * 4 + 1] = 40;
        a[i * 4 + 2] = 30;
        a[i * 4 + 3] = 255;
      }
      return a;
    };
    const prev = makeRgba();
    const curr = makeRgba();
    const next = makeRgba();

    // Pure white golf ball at (5, 5): R=240, G=240, B=240
    const wi = (5 * w + 5) * 4;
    curr[wi] = 240;
    curr[wi + 1] = 240;
    curr[wi + 2] = 240;

    // Bright yellow distractor at (10, 10): R=245, G=235, B=20
    const yi = (10 * w + 10) * 4;
    curr[yi] = 245;
    curr[yi + 1] = 235;
    curr[yi + 2] = 20;

    const delta = computeAchromaticDelta(prev, curr, next, w, h, 0, 0, 0, 0);
    expect(delta[5 * w + 5]).toBeGreaterThan(180);
    expect(delta[10 * w + 10]).toBe(0);
  });
});
