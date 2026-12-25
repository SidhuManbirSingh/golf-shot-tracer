import type { DetectionMode, HudMetrics, ManualAnchors, TrackerConfig } from '../cv/types.ts';

export type AnchorEditMode = keyof ManualAnchors | null;
export type InputSourceKind = 'camera' | 'video';

interface HudProps {
  sourceKind: InputSourceKind;
  onSelectSource: (kind: InputSourceKind) => void;
  onUploadVideo: (file: File) => void;
  onUploadOnnx: (file: File) => void;
  config: TrackerConfig;
  onUpdateConfig: (patch: Partial<TrackerConfig>) => void;
  metrics: HudMetrics;
  debugEnabled: boolean;
  onToggleDebug: () => void;
  settingsOpen: boolean;
  onToggleSettings: () => void;
  anchorEditMode: AnchorEditMode;
  onSetAnchorEditMode: (mode: AnchorEditMode) => void;
  onClearAnchors: () => void;
  onArmOrReset: () => void;
  cameraError: string | null;
}

const TRACER_COLORS = [
  { label: 'Solar Orange', value: '#f97316' },
  { label: 'Sky Cyan', value: '#38bdf8' },
  { label: 'Volt Yellow', value: '#facc15' },
  { label: 'Neon Green', value: '#4ade80' },
  { label: 'Crimson', value: '#fb7185' },
];

export function Hud({
  sourceKind,
  onSelectSource,
  onUploadVideo,
  onUploadOnnx,
  config,
  onUpdateConfig,
  metrics,
  debugEnabled,
  onToggleDebug,
  settingsOpen,
  onToggleSettings,
  anchorEditMode,
  onSetAnchorEditMode,
  onClearAnchors,
  onArmOrReset,
  cameraError,
}: HudProps) {
  const isTracking = metrics.trackerState === 'TRACKING';
  const isArmed = metrics.trackerState === 'ARMED';

  const handleModeChange = (mode: DetectionMode) => {
    onUpdateConfig({ mode });
  };

  return (
    <div className="hud-layer">
      {/* Top Bar */}
      <header className="hud-top">
        <div className="pill-group">
          <button
            type="button"
            className={`pill-btn ${sourceKind === 'camera' ? 'active' : ''}`}
            onClick={() => onSelectSource('camera')}
          >
            Camera
          </button>
          <label className={`pill-btn ${sourceKind === 'video' ? 'active' : ''}`}>
            Upload Video
            <input
              type="file"
              accept="video/*"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onUploadVideo(file);
                e.currentTarget.value = '';
              }}
            />
          </label>
        </div>

        <div className="hud-stats">
          <span className="badge fps">{metrics.fps.toFixed(0)} FPS</span>
          <span className="badge ms">{metrics.cvMs.toFixed(1)}ms</span>
          <span className={`badge state state-${metrics.trackerState.toLowerCase()}`}>
            {metrics.trackerState}
          </span>
          <button
            type="button"
            className={`pill-btn ${debugEnabled ? 'active-warn' : ''}`}
            onClick={onToggleDebug}
          >
            Debug
          </button>
        </div>
      </header>

      {/* Error / Hint Banner */}
      {cameraError && (
        <div className="banner-error">
          <strong>Camera Notice:</strong> {cameraError}
        </div>
      )}

      {anchorEditMode && (
        <div className="banner-hint">
          Tap on the video to place <strong>{anchorEditMode.toUpperCase()}</strong> anchor
          <button
            type="button"
            className="mini-clear"
            onClick={() => onSetAnchorEditMode(null)}
          >
            Done
          </button>
        </div>
      )}

      {/* Expandable Settings Sheet */}
      {settingsOpen && (
        <section className="settings-sheet">
          <div className="setting-row">
            <label>
              Detection Engine
              <div className="pill-group compact">
                <button
                  type="button"
                  className={`pill-btn ${config.mode === 'classical' ? 'active' : ''}`}
                  onClick={() => handleModeChange('classical')}
                >
                  Classical CV
                </button>
                <button
                  type="button"
                  className={`pill-btn ${config.mode === 'hybrid-ml' ? 'active' : ''}`}
                  onClick={() => handleModeChange('hybrid-ml')}
                >
                  Hybrid ML
                </button>
              </div>
            </label>
          </div>

          <div className="setting-row">
            <label>
              <span>Sensitivity: {config.sensitivity}</span>
              <input
                type="range"
                min={10}
                max={95}
                value={config.sensitivity}
                onChange={(e) => onUpdateConfig({ sensitivity: Number(e.target.value) })}
              />
            </label>
          </div>

          <div className="setting-row">
            <label>
              <span>Min Ball Brightness: {config.minBallLuminance}</span>
              <input
                type="range"
                min={90}
                max={240}
                value={config.minBallLuminance}
                onChange={(e) => onUpdateConfig({ minBallLuminance: Number(e.target.value) })}
              />
            </label>
          </div>

          <div className="setting-row">
            <span>Tracer Color</span>
            <div className="swatch-row">
              {TRACER_COLORS.map((c) => (
                <button
                  key={c.value}
                  type="button"
                  aria-label={c.label}
                  className={`swatch ${config.tracerColor === c.value ? 'selected' : ''}`}
                  style={{ backgroundColor: c.value }}
                  onClick={() => onUpdateConfig({ tracerColor: c.value })}
                />
              ))}
            </div>
          </div>

          <div className="setting-row ml-row">
            <div className="ml-info">
              <span>ONNX Model:</span>
              <strong>
                {metrics.mlStatus === 'ready'
                  ? `Ready (${metrics.mlBackend.toUpperCase()}, ${metrics.mlMs.toFixed(0)}ms)`
                  : metrics.mlStatus === 'loading'
                    ? 'Loading...'
                    : metrics.mlStatus === 'error'
                      ? 'Error loading'
                      : 'Not loaded'}
              </strong>
            </div>
            <label className="pill-btn">
              Load .onnx
              <input
                type="file"
                accept=".onnx"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) onUploadOnnx(f);
                  e.currentTarget.value = '';
                }}
              />
            </label>
          </div>
        </section>
      )}

      {/* Bottom Action Bar */}
      <footer className="hud-bottom">
        <div className="anchor-pills">
          <button
            type="button"
            className={`pill-btn ${anchorEditMode === 'impact' ? 'active-sky' : ''}`}
            onClick={() =>
              onSetAnchorEditMode(anchorEditMode === 'impact' ? null : 'impact')
            }
          >
            Tap Impact
          </button>
          <button
            type="button"
            className={`pill-btn ${anchorEditMode === 'landing' ? 'active-orange' : ''}`}
            onClick={() =>
              onSetAnchorEditMode(anchorEditMode === 'landing' ? null : 'landing')
            }
          >
            Tap Landing
          </button>
          <button type="button" className="pill-btn" onClick={onClearAnchors}>
            Clear
          </button>
        </div>

        <div className="primary-actions">
          <button
            type="button"
            className={`arm-btn ${isArmed ? 'armed' : ''} ${isTracking ? 'tracking' : ''}`}
            onClick={onArmOrReset}
          >
            {metrics.trackerState === 'IDLE'
              ? 'ARM SHOT'
              : metrics.trackerState === 'ARMED'
                ? 'LISTENING...'
                : 'RESET'}
          </button>
          <button
            type="button"
            className={`pill-btn ${settingsOpen ? 'active' : ''}`}
            onClick={onToggleSettings}
          >
            Settings
          </button>
        </div>
      </footer>
    </div>
  );
}
