export interface Point2D {
  x: number;
  y: number;
}

export interface NormalizedPoint {
  /** Normalized horizontal coordinate [0..1] */
  x: number;
  /** Normalized vertical coordinate [0..1] */
  y: number;
}

export interface BBox {
  /** Normalized [0..1] */
  x: number;
  y: number;
  w: number;
  h: number;
}

export type BlobRejectReason =
  | 'accepted'
  | 'area_too_small'
  | 'area_too_large'
  | 'low_circularity'
  | 'aspect_ratio'
  | 'low_contrast'
  | 'below_tee_plane'
  | 'out_of_gate';

export interface BlobCandidate {
  id: number;
  centroid: NormalizedPoint;
  bbox: BBox;
  areaPx: number;
  circularity: number;
  aspectRatio: number;
  peakLum: number;
  contrast: number;
  score: number;
  rejectReason: BlobRejectReason;
}

export interface MlDetection {
  bbox: BBox;
  centroid: NormalizedPoint;
  confidence: number;
  classId: number;
}

export interface KalmanState {
  x: number;
  y: number;
  vx: number;
  vy: number;
  ax: number;
  ay: number;
  /** Mahalanobis-derived search radius in normalized coordinates */
  gateRadius: number;
  covarianceTrace: number;
}

export interface TrackObservation {
  t: number;
  x: number;
  y: number;
  source: 'classical' | 'ml';
  confidence: number;
  isInlier?: boolean;
}

export interface ManualAnchors {
  impact: NormalizedPoint | null;
  apex: NormalizedPoint | null;
  landing: NormalizedPoint | null;
}

export interface TrajectoryCurve {
  points: NormalizedPoint[];
  apex: NormalizedPoint;
  impact: NormalizedPoint;
  landing: NormalizedPoint;
  inlierRatio: number;
  flightTimeSec: number;
  source: 'auto' | 'hybrid' | 'manual';
}

export type TrackerState = 'IDLE' | 'ARMED' | 'TRACKING' | 'COMPLETE';
export type DetectionMode = 'classical' | 'hybrid-ml';
export type TracerStyle = 'both' | 'line' | 'boxes';
export type Handedness = 'right' | 'left';
export type ImpactSource = 'audio' | 'motion_fallback' | 'manual';
export type FailureReason =
  | 'sky_overexposed'
  | 'no_audio_impact'
  | 'low_contrast'
  | 'filtered_backswing'
  | 'insufficient_detections';

export interface TrackerConfig {
  /** 0..100 sensitivity slider */
  sensitivity: number;
  /** Minimum luminance [0..255] for a candidate ball pixel */
  minBallLuminance: number;
  /** Processing width in pixels for classical CV */
  processWidth: number;
  /** Detection mode */
  mode: DetectionMode;
  /** Tracer color hex */
  tracerColor: string;
  /** Visual overlay style */
  tracerStyle: TracerStyle;
  /** Golfer handedness for forward launch-wedge & anti-backswing gating */
  handedness?: Handedness;
}

export interface TrackedFrameBox {
  timeSec: number;
  x: number;
  y: number;
  source: 'tee' | 'yolo' | 'tophat';
}

export interface ShotAnalysisResult {
  status?: 'tracked' | 'no_ball_detected';
  failureReason?: FailureReason | null;
  failureMessage?: string | null;
  impactSource?: ImpactSource;
  skyClippedPct?: number;
  rejectedTrackCount?: number;
  impactTimeSec: number;
  endTimeSec: number;
  flightTimeSec: number;
  estCarryMeters: number | null;
  trackedCount: number;
  /** Stabilized camera pan offsets per frame timestamp */
  frameTimes: number[];
  cumDxNorm: number[];
  cumDyNorm: number[];
  /** World-space curve points sampled per frame from impact..end */
  curveWorldPoints: Array<{ timeSec: number; wx: number; wy: number }>;
  /** Observed detection boxes in world space */
  trackedWorldBoxes: Array<{ timeSec: number; wx: number; wy: number; source: 'tee' | 'yolo' | 'tophat' }>;
  impactNorm: NormalizedPoint;
  apexNorm: NormalizedPoint;
  landingNorm: NormalizedPoint;
}

export interface DebugFrameSnapshot {
  maskWidth: number;
  maskHeight: number;
  motionMask: Uint8Array | null;
  cameraShake: boolean;
  acceptedBlobs: BlobCandidate[];
  rejectedBlobs: BlobCandidate[];
  mlDetections: MlDetection[];
  recommendedRoi: BBox | null;
  kalman: KalmanState | null;
  trackerState: TrackerState;
  observationCount: number;
  inlierCount: number;
}

export interface HudMetrics {
  fps: number;
  cvMs: number;
  mlMs: number;
  trackerState: TrackerState;
  observationCount: number;
  inlierRatio: number;
  cameraShake: boolean;
  mlStatus: 'idle' | 'loading' | 'ready' | 'error';
  mlBackend: string;
}
