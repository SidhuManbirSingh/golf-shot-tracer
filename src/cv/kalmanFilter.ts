import type { KalmanState } from './types.ts';

/**
 * 6-state 2D Constant-Acceleration Kalman Filter in normalized [0..1] image coordinates.
 * State vector: [x, y, vx, vy, ax, ay]
 * Includes downward screen-space gravity prior (ay > 0) and mild aerodynamic drag.
 */
export class KalmanFilter2D {
  private s = new Float64Array(6);
  private P = new Float64Array(36);
  private initialized = false;
  private defaultGravity = 0.42; // normalized screen units / s^2

  public isInitialized(): boolean {
    return this.initialized;
  }

  public reset(): void {
    this.s.fill(0);
    this.P.fill(0);
    this.initialized = false;
  }

  public init(
    x: number,
    y: number,
    vx = 0,
    vy = -0.35,
    gravity = this.defaultGravity
  ): void {
    this.s[0] = x;
    this.s[1] = y;
    this.s[2] = vx;
    this.s[3] = vy;
    this.s[4] = 0;
    this.s[5] = gravity;

    this.P.fill(0);
    const diag = [0.0004, 0.0004, 0.08, 0.12, 0.15, 0.15];
    for (let i = 0; i < 6; i++) {
      this.P[i * 6 + i] = diag[i];
    }
    this.initialized = true;
  }

  public predict(dt: number): KalmanState {
    if (!this.initialized) {
      return this.getState();
    }
    const clampedDt = Math.max(0.002, Math.min(0.1, dt));
    const dt2 = 0.5 * clampedDt * clampedDt;

    // Mild aerodynamic drag damping on velocity
    const drag = Math.exp(-0.35 * clampedDt);

    const x = this.s[0];
    const y = this.s[1];
    const vx = this.s[2];
    const vy = this.s[3];
    const ax = this.s[4];
    const ay = this.s[5];

    this.s[0] = x + vx * clampedDt + ax * dt2;
    this.s[1] = y + vy * clampedDt + ay * dt2;
    this.s[2] = (vx + ax * clampedDt) * drag;
    this.s[3] = (vy + ay * clampedDt) * drag;
    // Gentle pull of ay toward gravity prior
    this.s[5] = ay * 0.96 + this.defaultGravity * 0.04;

    // F = state transition matrix (row-major 6x6)
    const F = [
      1, 0, clampedDt, 0, dt2, 0,
      0, 1, 0, clampedDt, 0, dt2,
      0, 0, drag, 0, clampedDt * drag, 0,
      0, 0, 0, drag, 0, clampedDt * drag,
      0, 0, 0, 0, 1, 0,
      0, 0, 0, 0, 0, 1,
    ];

    // FP = F * P
    const FP = new Float64Array(36);
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        let sum = 0;
        for (let k = 0; k < 6; k++) {
          sum += F[r * 6 + k] * this.P[k * 6 + c];
        }
        FP[r * 6 + c] = sum;
      }
    }

    // P = FP * F^T + Q
    const qPos = 0.00018 * clampedDt;
    const qVel = 0.045 * clampedDt;
    const qAcc = 0.09 * clampedDt;
    const qDiag = [qPos, qPos, qVel, qVel, qAcc, qAcc];

    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        let sum = 0;
        for (let k = 0; k < 6; k++) {
          sum += FP[r * 6 + k] * F[c * 6 + k];
        }
        this.P[r * 6 + c] = sum + (r === c ? qDiag[r] : 0);
      }
    }

    return this.getState();
  }

  /**
   * Mahalanobis distance between predicted (x, y) and candidate measurement (mx, my).
   */
  public mahalanobisDistance(mx: number, my: number, measNoise = 0.00035): number {
    const dx = mx - this.s[0];
    const dy = my - this.s[1];
    const s00 = this.P[0] + measNoise;
    const s01 = this.P[1];
    const s10 = this.P[6];
    const s11 = this.P[7] + measNoise;
    const det = s00 * s11 - s01 * s10;
    if (det <= 1e-12) return Math.hypot(dx, dy) * 100;

    const inv00 = s11 / det;
    const inv01 = -s01 / det;
    const inv10 = -s10 / det;
    const inv11 = s00 / det;

    const d2 = dx * (inv00 * dx + inv01 * dy) + dy * (inv10 * dx + inv11 * dy);
    return Math.sqrt(Math.max(0, d2));
  }

  public update(mx: number, my: number, measNoise = 0.00035): KalmanState {
    if (!this.initialized) {
      this.init(mx, my);
      return this.getState();
    }

    // H = [I_2x2 | 0_2x4], S = P_0:2,0:2 + R
    const s00 = this.P[0] + measNoise;
    const s01 = this.P[1];
    const s10 = this.P[6];
    const s11 = this.P[7] + measNoise;
    const det = s00 * s11 - s01 * s10;
    if (det <= 1e-12) return this.getState();

    const inv00 = s11 / det;
    const inv01 = -s01 / det;
    const inv10 = -s10 / det;
    const inv11 = s00 / det;

    // K = P * H^T * S^-1 (6x2)
    const K = new Float64Array(12);
    for (let r = 0; r < 6; r++) {
      const p0 = this.P[r * 6 + 0];
      const p1 = this.P[r * 6 + 1];
      K[r * 2 + 0] = p0 * inv00 + p1 * inv10;
      K[r * 2 + 1] = p0 * inv01 + p1 * inv11;
    }

    const innovX = mx - this.s[0];
    const innovY = my - this.s[1];

    for (let r = 0; r < 6; r++) {
      this.s[r] += K[r * 2 + 0] * innovX + K[r * 2 + 1] * innovY;
    }

    // P = (I - K*H) * P
    const newP = new Float64Array(36);
    for (let r = 0; r < 6; r++) {
      const k0 = K[r * 2 + 0];
      const k1 = K[r * 2 + 1];
      for (let c = 0; c < 6; c++) {
        newP[r * 6 + c] = this.P[r * 6 + c] - (k0 * this.P[0 * 6 + c] + k1 * this.P[1 * 6 + c]);
      }
    }
    this.P.set(newP);

    return this.getState();
  }

  public getPredictedGateRadius(): number {
    const std = Math.sqrt(Math.max(1e-6, this.P[0] + this.P[7]));
    return Math.max(0.035, Math.min(0.22, std * 3.0));
  }

  public getState(): KalmanState {
    const trace = this.P[0] + this.P[7] + this.P[14] + this.P[21];
    return {
      x: this.s[0],
      y: this.s[1],
      vx: this.s[2],
      vy: this.s[3],
      ax: this.s[4],
      ay: this.s[5],
      gateRadius: this.getPredictedGateRadius(),
      covarianceTrace: trace,
    };
  }
}
