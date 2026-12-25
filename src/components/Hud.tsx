import type { ManualAnchors, ShotAnalysisResult, TrackerConfig, TracerStyle } from '../cv/types.ts';

export type AnchorEditMode = keyof ManualAnchors | null;
export type InputSourceKind = 'camera' | 'video';

interface HudProps {
  sourceKind: InputSourceKind;
  onSelectCamera: () => void;
  onUploadVideo: (file: File) => void;
  config: TrackerConfig;
  onUpdateConfig: (patch: Partial<TrackerConfig>) => void;
  isRecording: boolean;
  recordingSec: number;
  onToggleRecord: () => void;
  analysisProgress: { pct: number; label: string } | null;
  analysisResult: ShotAnalysisResult | null;
  onReanalyze: () => void;
  settingsOpen: boolean;
  onToggleSettings: (open?: boolean) => void;
  anchorEditMode: AnchorEditMode;
  onSetAnchorEditMode: (mode: AnchorEditMode) => void;
  onClearAnchors: () => void;
  notice: string | null;
  onDismissNotice: () => void;
}

const TRACER_COLORS = [
  { label: 'Solar Orange', value: '#f97316' },
  { label: 'Sky Cyan', value: '#38bdf8' },
  { label: 'Volt Yellow', value: '#facc15' },
  { label: 'Neon Green', value: '#4ade80' },
  { label: 'Crimson', value: '#fb7185' },
];

const STYLES: Array<{ label: string; value: TracerStyle }> = [
  { label: 'Line + Boxes', value: 'both' },
  { label: 'Tracer Line', value: 'line' },
  { label: 'Tracking Boxes', value: 'boxes' },
];

export function Hud({
  sourceKind,
  onSelectCamera,
  onUploadVideo,
  config,
  onUpdateConfig,
  isRecording,
  recordingSec,
  onToggleRecord,
  analysisProgress,
  analysisResult,
  onReanalyze,
  settingsOpen,
  onToggleSettings,
  anchorEditMode,
  onSetAnchorEditMode,
  onClearAnchors,
  notice,
  onDismissNotice,
}: HudProps) {
  return (
    <div className="hud-layer">
      {/* Top Bar */}
      <header className="hud-top">
        <div className="pill-group">
          <button
            type="button"
            className={`pill-btn ${sourceKind === 'camera' ? 'active' : ''}`}
            onClick={onSelectCamera}
          >
            {sourceKind === 'video' ? 'New Shot (Camera)' : 'Camera'}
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
          {analysisResult && (
            <span className="badge flight">
              {analysisResult.flightTimeSec.toFixed(2)}s
              {analysisResult.estCarryMeters ? ` · ~${analysisResult.estCarryMeters}m` : ''}
            </span>
          )}
          <button
            type="button"
            className={`pill-btn ${settingsOpen ? 'active' : ''}`}
            onClick={() => onToggleSettings(!settingsOpen)}
          >
            Settings
          </button>
        </div>
      </header>

      {/* Notice / Progress / Anchor Hint */}
      <div className="hud-center">
        {notice && (
          <div className="banner-error">
            <span>{notice}</span>
            <button type="button" className="mini-clear" onClick={onDismissNotice}>
              OK
            </button>
          </div>
        )}

        {analysisProgress && (
          <div className="progress-card">
            <div className="progress-head">
              <span>{analysisProgress.label}</span>
              <strong>{analysisProgress.pct}%</strong>
            </div>
            <div className="progress-track">
              <div
                className="progress-fill"
                style={{ width: `${Math.max(4, analysisProgress.pct)}%` }}
              />
            </div>
          </div>
        )}

        {anchorEditMode && (
          <div className="banner-hint">
            Tap on the video to set <strong>{anchorEditMode === 'impact' ? 'TEE' : anchorEditMode.toUpperCase()}</strong>
            <button
              type="button"
              className="mini-clear"
              onClick={() => onSetAnchorEditMode(null)}
            >
              Done
            </button>
          </div>
        )}
      </div>

      {/* Settings Modal with click-outside backdrop & explicit Close */}
      {settingsOpen && (
        <div
          className="modal-backdrop"
          onClick={() => onToggleSettings(false)}
          role="presentation"
        >
          <section
            className="settings-sheet"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="settings-header">
              <strong>Tracer Settings</strong>
              <button
                type="button"
                className="close-btn"
                aria-label="Close settings"
                onClick={() => onToggleSettings(false)}
              >
                ✕
              </button>
            </div>

            <div className="setting-row">
              <span>Display Style</span>
              <div className="pill-group compact">
                {STYLES.map((s) => (
                  <button
                    key={s.value}
                    type="button"
                    className={`pill-btn ${config.tracerStyle === s.value ? 'active' : ''}`}
                    onClick={() => onUpdateConfig({ tracerStyle: s.value })}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="setting-row">
              <label>
                <span>Sensitivity: {config.sensitivity}</span>
                <input
                  type="range"
                  min={15}
                  max={95}
                  value={config.sensitivity}
                  onChange={(e) => onUpdateConfig({ sensitivity: Number(e.target.value) })}
                />
              </label>
            </div>

            <div className="setting-row">
              <label>
                <span>Ball Brightness: {config.minBallLuminance}</span>
                <input
                  type="range"
                  min={90}
                  max={235}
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

            <button
              type="button"
              className="done-btn"
              onClick={() => onToggleSettings(false)}
            >
              Done
            </button>
          </section>
        </div>
      )}

      {/* Bottom Action Bar */}
      <footer className="hud-bottom">
        {sourceKind === 'camera' ? (
          <div className="record-bar">
            {isRecording && (
              <span className="rec-timer">● {recordingSec.toFixed(1)}s / 15s</span>
            )}
            <button
              type="button"
              className={`record-btn ${isRecording ? 'recording' : ''}`}
              onClick={onToggleRecord}
              disabled={analysisProgress !== null}
            >
              {isRecording ? '■ Stop & Trace' : '● Record Shot'}
            </button>
          </div>
        ) : (
          <div className="anchor-pills">
            <button
              type="button"
              className={`pill-btn ${anchorEditMode === 'impact' ? 'active-sky' : ''}`}
              onClick={() =>
                onSetAnchorEditMode(anchorEditMode === 'impact' ? null : 'impact')
              }
            >
              Tap Tee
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
            <button
              type="button"
              className="pill-btn active-sky"
              onClick={onReanalyze}
              disabled={analysisProgress !== null}
            >
              Re-Trace
            </button>
          </div>
        )}
      </footer>
    </div>
  );
}
