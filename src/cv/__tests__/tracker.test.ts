import { describe, expect, it } from 'vitest';
import { BlobFilter } from '../blobFilter.ts';
import { KalmanFilter2D } from '../kalmanFilter.ts';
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
      // Drop frames 12..16 to simulate bright sky occlusion
      if (i < 12 || i > 16) {
        kf.update(trueX, trueY, 0.0002);
      }
    }

    const st = kf.getState();
    const tEnd = 30 * dt;
    const expectedX = x0 + vx0 * tEnd;
    const expectedY = y0 + vy0 * tEnd + 0.5 * g * tEnd * tEnd;

    expect(Math.abs(st.x - expectedX)).toBeLessThan(0.03);
    expect(Math.abs(st.y - expectedY)).toBeLessThan(0.03);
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
    // Inject 4 outlier clutter observations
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
    expect(curve!.apex.y).toBeLessThan(0.65);
  });
});

describe('BlobFilter', () => {
  it('accepts a small bright circular ball and rejects large clutter', () => {
    const w = 120;
    const h = 90;
    const mask = new Uint8Array(w * h);
    const lum = new Uint8Array(w * h);
    lum.fill(60);

    // Small 3x3 ball at (40, 30)
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const idx = (30 + dy) * w + (40 + dx);
        mask[idx] = 1;
        lum[idx] = 240;
      }
    }

    // Large 12x12 clutter block at (80, 60)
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
