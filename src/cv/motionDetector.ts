export interface MotionResult {
  width: number;
  height: number;
  currLum: Uint8Array;
  motionMask: Uint8Array;
  activePixelCount: number;
  cameraShake: boolean;
}

/**
 * Downscaled luminance frame-differencing + EMA background model.
 * Uses preallocated typed arrays to avoid GC pauses at 60 fps.
 */
export class MotionDetector {
  private width = 0;
  private height = 0;
  private bgLum = new Float32Array(0);
  private prevLum = new Uint8Array(0);
  private currLum = new Uint8Array(0);
  private motionMask = new Uint8Array(0);
  private initialized = false;

  public reset(): void {
    this.initialized = false;
    this.motionMask.fill(0);
  }

  private allocate(width: number, height: number): void {
    const len = width * height;
    this.width = width;
    this.height = height;
    this.bgLum = new Float32Array(len);
    this.prevLum = new Uint8Array(len);
    this.currLum = new Uint8Array(len);
    this.motionMask = new Uint8Array(len);
    this.initialized = false;
  }

  public process(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    sensitivity: number,
    minBallLuminance: number
  ): MotionResult {
    if (width !== this.width || height !== this.height) {
      this.allocate(width, height);
    }

    const len = width * height;
    // Map sensitivity [0..100] -> diff thresholds
    const normSens = Math.max(0, Math.min(100, sensitivity)) / 100;
    const frameDiffThresh = Math.round(34 - normSens * 22); // 34 down to 12
    const bgDiffThresh = Math.round(30 - normSens * 18); // 30 down to 12
    const lumFloor = Math.max(40, Math.min(245, minBallLuminance - Math.round(normSens * 35)));

    // Compute BT.601 integer luminance
    for (let i = 0, p = 0; i < len; i++, p += 4) {
      const lum = (77 * rgba[p] + 150 * rgba[p + 1] + 29 * rgba[p + 2]) >> 8;
      this.currLum[i] = lum;
    }

    if (!this.initialized) {
      for (let i = 0; i < len; i++) {
        this.bgLum[i] = this.currLum[i];
        this.prevLum[i] = this.currLum[i];
      }
      this.motionMask.fill(0);
      this.initialized = true;
      return {
        width,
        height,
        currLum: this.currLum,
        motionMask: this.motionMask,
        activePixelCount: 0,
        cameraShake: false,
      };
    }

    let activePixelCount = 0;
    for (let i = 0; i < len; i++) {
      const c = this.currLum[i];
      const p = this.prevLum[i];
      const b = this.bgLum[i];

      const dPrev = c > p ? c - p : p - c;
      const dBg = c > b ? c - b : b - c;

      if (dPrev >= frameDiffThresh && dBg >= bgDiffThresh && c >= lumFloor) {
        this.motionMask[i] = 1;
        activePixelCount++;
      } else {
        this.motionMask[i] = 0;
      }
    }

    // Global camera-shake guard: >12% moving pixels indicates pan/bump
    const cameraShake = activePixelCount > len * 0.12;
    const alpha = cameraShake ? 0.35 : 0.04;
    const invAlpha = 1 - alpha;

    for (let i = 0; i < len; i++) {
      const c = this.currLum[i];
      // Update background slower on foreground pixels unless shaking
      if (cameraShake || this.motionMask[i] === 0) {
        this.bgLum[i] = this.bgLum[i] * invAlpha + c * alpha;
      }
      this.prevLum[i] = c;
    }

    if (cameraShake) {
      this.motionMask.fill(0);
      activePixelCount = 0;
    }

    return {
      width,
      height,
      currLum: this.currLum,
      motionMask: this.motionMask,
      activePixelCount,
      cameraShake,
    };
  }
}
