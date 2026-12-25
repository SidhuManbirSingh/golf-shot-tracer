import { BlobFilter } from './blobFilter.ts';
import { KalmanFilter2D } from './kalmanFilter.ts';
import { MotionDetector } from './motionDetector.ts';
import { fitShotTrajectory } from './trajectoryFitter.ts';
import type {
  BBox,
  BlobCandidate,
  DebugFrameSnapshot,
  ManualAnchors,
  MlDetection,
  NormalizedPoint,
  TrackObservation,
  TrackerConfig,
  TrackerState,
  TrajectoryCurve,
} from './types.ts';

export interface PipelineStepOutput {
  curve: TrajectoryCurve | null;
  debug: DebugFrameSnapshot;
  state: TrackerState;
  recommendedRoi: BBox | null;
}

/**
 * Coordinates frame differencing, blob filtering, optional ML detections,
 * 2D Kalman tracking, and RANSAC parabolic curve fitting.
 */
export class ShotTrackerPipeline {
  private motion = new MotionDetector();
  private blobFilter = new BlobFilter();
  private kalman = new KalmanFilter2D();

  private state: TrackerState = 'IDLE';
  private observations: TrackObservation[] = [];
  private candidateStreak: TrackObservation[] = [];
  private anchors: ManualAnchors = { impact: null, apex: null, landing: null };
  private cachedCurve: TrajectoryCurve | null = null;
  private lastFrameTimeSec = 0;
  private missedFrames = 0;
  private framesSinceLaunch = 0;

  public getState(): TrackerState {
    return this.state;
  }

  public getAnchors(): ManualAnchors {
    return { ...this.anchors };
  }

  public getCurve(): TrajectoryCurve | null {
    return this.cachedCurve;
  }

  public arm(): void {
    this.motion.reset();
    this.kalman.reset();
    this.observations = [];
    this.candidateStreak = [];
    this.cachedCurve = null;
    this.missedFrames = 0;
    this.framesSinceLaunch = 0;
    this.state = 'ARMED';
  }

  public reset(): void {
    this.motion.reset();
    this.kalman.reset();
    this.observations = [];
    this.candidateStreak = [];
    this.cachedCurve = null;
    this.missedFrames = 0;
    this.framesSinceLaunch = 0;
    this.state = 'IDLE';
  }

  public setAnchor(kind: keyof ManualAnchors, pt: NormalizedPoint | null): void {
    this.anchors[kind] = pt ? { x: pt.x, y: pt.y } : null;
    this.cachedCurve = fitShotTrajectory(this.observations, this.anchors);
  }

  public clearAnchors(): void {
    this.anchors = { impact: null, apex: null, landing: null };
    this.cachedCurve = fitShotTrajectory(this.observations, this.anchors);
  }

  public getRecommendedRoi(): BBox | null {
    if (this.state === 'TRACKING' && this.kalman.isInitialized()) {
      const k = this.kalman.getState();
      const size = Math.max(0.28, Math.min(0.45, k.gateRadius * 2.5));
      return {
        x: Math.max(0, Math.min(1 - size, k.x - size * 0.5)),
        y: Math.max(0, Math.min(1 - size, k.y - size * 0.5)),
        w: size,
        h: size,
      };
    }

    if (this.anchors.impact) {
      const size = 0.42;
      return {
        x: Math.max(0, Math.min(1 - size, this.anchors.impact.x - size * 0.5)),
        y: Math.max(0, Math.min(1 - size, this.anchors.impact.y - size * 0.72)),
        w: size,
        h: size,
      };
    }

    // Default down-the-line launch zone (lower-center tee area)
    return { x: 0.25, y: 0.35, w: 0.5, h: 0.55 };
  }

  public processFrame(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    timestampSec: number,
    config: TrackerConfig,
    mlDetections: MlDetection[] = []
  ): PipelineStepOutput {
    const dt =
      this.lastFrameTimeSec > 0
        ? Math.max(0.004, Math.min(0.1, timestampSec - this.lastFrameTimeSec))
        : 1 / 60;
    this.lastFrameTimeSec = timestampSec;

    const motionRes = this.motion.process(
      rgba,
      width,
      height,
      config.sensitivity,
      config.minBallLuminance
    );

    const blobRes = this.blobFilter.filter(
      motionRes.motionMask,
      motionRes.currLum,
      width,
      height,
      {
        sensitivity: config.sensitivity,
        framesSinceLaunch: this.framesSinceLaunch,
        impactAnchor: this.anchors.impact,
      }
    );

    const acceptedBlobs: BlobCandidate[] = blobRes.accepted;
    const rejectedBlobs: BlobCandidate[] = blobRes.rejected;

    if (this.state === 'ARMED' && !motionRes.cameraShake) {
      this.handleArmedFrame(timestampSec, acceptedBlobs, mlDetections);
    } else if (this.state === 'TRACKING') {
      this.framesSinceLaunch++;
      if (!motionRes.cameraShake) {
        this.handleTrackingFrame(timestampSec, dt, acceptedBlobs, mlDetections);
      } else {
        this.kalman.predict(dt);
        this.missedFrames++;
      }

      if (this.missedFrames > 14 && this.observations.length >= 4) {
        this.state = 'COMPLETE';
        this.cachedCurve = fitShotTrajectory(this.observations, this.anchors);
      }
    }

    // Always allow manual impact+landing curve preview
    if (!this.cachedCurve && this.anchors.impact && this.anchors.landing) {
      this.cachedCurve = fitShotTrajectory(this.observations, this.anchors);
    }

    const inlierCount = this.observations.filter((o) => o.isInlier !== false).length;

    return {
      curve: this.cachedCurve,
      state: this.state,
      recommendedRoi: this.getRecommendedRoi(),
      debug: {
        maskWidth: motionRes.width,
        maskHeight: motionRes.height,
        motionMask: motionRes.motionMask,
        cameraShake: motionRes.cameraShake,
        acceptedBlobs,
        rejectedBlobs,
        mlDetections,
        recommendedRoi: this.getRecommendedRoi(),
        kalman: this.kalman.isInitialized() ? this.kalman.getState() : null,
        trackerState: this.state,
        observationCount: this.observations.length,
        inlierCount,
      },
    };
  }

  private handleArmedFrame(
    t: number,
    blobs: BlobCandidate[],
    mlDetections: MlDetection[]
  ): void {
    const bestMl = mlDetections[0];
    const bestBlob = blobs[0];

    const candidate: TrackObservation | null = bestMl
      ? {
          t,
          x: bestMl.centroid.x,
          y: bestMl.centroid.y,
          source: 'ml',
          confidence: bestMl.confidence,
        }
      : bestBlob
        ? {
            t,
            x: bestBlob.centroid.x,
            y: bestBlob.centroid.y,
            source: 'classical',
            confidence: bestBlob.score,
          }
        : null;

    if (!candidate) {
      if (this.candidateStreak.length > 0 && t - this.candidateStreak[this.candidateStreak.length - 1].t > 0.12) {
        this.candidateStreak = [];
      }
      return;
    }

    // If impact anchor exists, require first streak point to start reasonably close to tee
    if (this.candidateStreak.length === 0 && this.anchors.impact) {
      const dist = Math.hypot(
        candidate.x - this.anchors.impact.x,
        candidate.y - this.anchors.impact.y
      );
      if (dist > 0.25) return;
    }

    this.candidateStreak.push(candidate);

    // M-of-N launch confirmation: 3 consistent detections moving upward
    if (this.candidateStreak.length >= 3) {
      const first = this.candidateStreak[0];
      const last = this.candidateStreak[this.candidateStreak.length - 1];
      const dt = Math.max(0.016, last.t - first.t);
      const vx = (last.x - first.x) / dt;
      const vy = (last.y - first.y) / dt;

      // Golf ball leaves upward (vy < -0.05) or fast horizontally
      if (vy < -0.04 || Math.hypot(vx, vy) > 0.2) {
        this.state = 'TRACKING';
        this.observations = [...this.candidateStreak];
        this.candidateStreak = [];
        this.framesSinceLaunch = this.observations.length;
        this.missedFrames = 0;
        this.kalman.init(last.x, last.y, vx, vy);
        this.cachedCurve = fitShotTrajectory(this.observations, this.anchors);
      } else {
        // Keep sliding window
        this.candidateStreak.shift();
      }
    }
  }

  private handleTrackingFrame(
    t: number,
    dt: number,
    blobs: BlobCandidate[],
    mlDetections: MlDetection[]
  ): void {
    this.kalman.predict(dt);
    const gate = this.kalman.getPredictedGateRadius();

    let chosen: TrackObservation | null = null;

    // 1. Prefer ML detection within gate
    let bestMlDist = Infinity;
    for (const det of mlDetections) {
      const dist = this.kalman.mahalanobisDistance(det.centroid.x, det.centroid.y, 0.00018);
      const euclid = Math.hypot(
        det.centroid.x - this.kalman.getState().x,
        det.centroid.y - this.kalman.getState().y
      );
      if (euclid <= gate * 1.4 && dist < bestMlDist) {
        bestMlDist = dist;
        chosen = {
          t,
          x: det.centroid.x,
          y: det.centroid.y,
          source: 'ml',
          confidence: det.confidence,
        };
      }
    }

    // 2. Fallback to classical blob within gate
    if (!chosen) {
      let bestDist = Infinity;
      for (const blob of blobs) {
        const euclid = Math.hypot(
          blob.centroid.x - this.kalman.getState().x,
          blob.centroid.y - this.kalman.getState().y
        );
        if (euclid > gate) {
          blob.rejectReason = 'out_of_gate';
          continue;
        }
        const mDist = this.kalman.mahalanobisDistance(blob.centroid.x, blob.centroid.y);
        if (mDist < bestDist) {
          bestDist = mDist;
          chosen = {
            t,
            x: blob.centroid.x,
            y: blob.centroid.y,
            source: 'classical',
            confidence: blob.score,
          };
        }
      }
    }

    if (chosen) {
      const measNoise = chosen.source === 'ml' ? 0.00015 : 0.00038;
      this.kalman.update(chosen.x, chosen.y, measNoise);
      this.observations.push(chosen);
      this.missedFrames = 0;
      this.cachedCurve = fitShotTrajectory(this.observations, this.anchors);
    } else {
      this.missedFrames++;
    }
  }
}
