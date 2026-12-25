import type { BlobCandidate, BlobRejectReason, NormalizedPoint } from './types.ts';

export interface BlobFilterOptions {
  sensitivity: number;
  framesSinceLaunch: number;
  impactAnchor: NormalizedPoint | null;
}

export interface BlobFilterResult {
  accepted: BlobCandidate[];
  rejected: BlobCandidate[];
}

/**
 * Zero-allocation 4-connected component labeling + golf-ball shape/contrast filtering.
 */
export class BlobFilter {
  private labels = new Int32Array(0);
  private queue = new Int32Array(0);

  private ensureCapacity(len: number): void {
    if (this.labels.length < len) {
      this.labels = new Int32Array(len);
      this.queue = new Int32Array(len);
    }
  }

  public filter(
    motionMask: Uint8Array,
    currLum: Uint8Array,
    width: number,
    height: number,
    options: BlobFilterOptions
  ): BlobFilterResult {
    const len = width * height;
    this.ensureCapacity(len);
    this.labels.fill(0, 0, len);

    const accepted: BlobCandidate[] = [];
    const rejected: BlobCandidate[] = [];

    const normSens = Math.max(0, Math.min(100, options.sensitivity)) / 100;
    const minAreaPx = options.framesSinceLaunch > 10 ? 2 : 3;
    const maxAreaPx = Math.round((width * height) * (0.0022 + normSens * 0.0015));
    // Early launch frames allow motion-blur streaks (higher aspect ratio, lower circularity)
    const isEarlyLaunch = options.framesSinceLaunch <= 6;
    const maxAspectRatio = isEarlyLaunch ? 4.8 : 2.6;
    const minCircularity = isEarlyLaunch ? 0.22 : 0.38;
    const minContrast = Math.round(24 - normSens * 12);

    let nextId = 1;

    for (let idx = 0; idx < len; idx++) {
      if (motionMask[idx] === 0 || this.labels[idx] !== 0) continue;

      const labelId = nextId++;
      let head = 0;
      let tail = 0;
      this.queue[tail++] = idx;
      this.labels[idx] = labelId;

      let area = 0;
      let sumX = 0;
      let sumY = 0;
      let minX = width;
      let maxX = 0;
      let minY = height;
      let maxY = 0;
      let perimeter = 0;
      let peakLum = 0;

      while (head < tail) {
        const cur = this.queue[head++];
        const x = cur % width;
        const y = (cur / width) | 0;

        area++;
        sumX += x;
        sumY += y;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;

        const lum = currLum[cur];
        if (lum > peakLum) peakLum = lum;

        let exposedEdges = 0;

        // Left
        if (x > 0) {
          const n = cur - 1;
          if (motionMask[n] === 1) {
            if (this.labels[n] === 0) {
              this.labels[n] = labelId;
              this.queue[tail++] = n;
            }
          } else {
            exposedEdges++;
          }
        } else {
          exposedEdges++;
        }

        // Right
        if (x + 1 < width) {
          const n = cur + 1;
          if (motionMask[n] === 1) {
            if (this.labels[n] === 0) {
              this.labels[n] = labelId;
              this.queue[tail++] = n;
            }
          } else {
            exposedEdges++;
          }
        } else {
          exposedEdges++;
        }

        // Up
        if (y > 0) {
          const n = cur - width;
          if (motionMask[n] === 1) {
            if (this.labels[n] === 0) {
              this.labels[n] = labelId;
              this.queue[tail++] = n;
            }
          } else {
            exposedEdges++;
          }
        } else {
          exposedEdges++;
        }

        // Down
        if (y + 1 < height) {
          const n = cur + width;
          if (motionMask[n] === 1) {
            if (this.labels[n] === 0) {
              this.labels[n] = labelId;
              this.queue[tail++] = n;
            }
          } else {
            exposedEdges++;
          }
        } else {
          exposedEdges++;
        }

        if (exposedEdges > 0) {
          perimeter += 1;
        }
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const aspectRatio = Math.max(bw, bh) / Math.max(1, Math.min(bw, bh));
      const circularity = perimeter > 0 ? (4 * Math.PI * area) / (perimeter * perimeter) : 0;

      // Sample immediate 2-px ring outside bbox for local contrast
      let ringSum = 0;
      let ringCount = 0;
      const rMinX = Math.max(0, minX - 2);
      const rMaxX = Math.min(width - 1, maxX + 2);
      const rMinY = Math.max(0, minY - 2);
      const rMaxY = Math.min(height - 1, maxY + 2);

      for (let rx = rMinX; rx <= rMaxX; rx++) {
        ringSum += currLum[rMinY * width + rx] + currLum[rMaxY * width + rx];
        ringCount += 2;
      }
      for (let ry = rMinY + 1; ry < rMaxY; ry++) {
        ringSum += currLum[ry * width + rMinX] + currLum[ry * width + rMaxX];
        ringCount += 2;
      }
      const ringMean = ringCount > 0 ? ringSum / ringCount : 0;
      const contrast = peakLum - ringMean;

      const cx = (sumX / area + 0.5) / width;
      const cy = (sumY / area + 0.5) / height;

      let rejectReason: BlobRejectReason = 'accepted';
      if (area < minAreaPx) {
        rejectReason = 'area_too_small';
      } else if (area > maxAreaPx) {
        rejectReason = 'area_too_large';
      } else if (aspectRatio > maxAspectRatio) {
        rejectReason = 'aspect_ratio';
      } else if (circularity < minCircularity && area > 6) {
        rejectReason = 'low_circularity';
      } else if (contrast < minContrast) {
        rejectReason = 'low_contrast';
      } else if (
        options.impactAnchor &&
        options.framesSinceLaunch <= 4 &&
        cy > options.impactAnchor.y + 0.08
      ) {
        rejectReason = 'below_tee_plane';
      }

      const score =
        Math.min(1, contrast / 80) * 0.45 +
        Math.min(1, circularity) * 0.35 +
        Math.min(1, peakLum / 255) * 0.2;

      const candidate: BlobCandidate = {
        id: labelId,
        centroid: { x: cx, y: cy },
        bbox: {
          x: minX / width,
          y: minY / height,
          w: bw / width,
          h: bh / height,
        },
        areaPx: area,
        circularity,
        aspectRatio,
        peakLum,
        contrast,
        score,
        rejectReason,
      };

      if (rejectReason === 'accepted') {
        accepted.push(candidate);
      } else {
        rejected.push(candidate);
      }
    }

    accepted.sort((a, b) => b.score - a.score);
    return { accepted, rejected };
  }
}
