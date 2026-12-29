import type { ManualAnchors, ShotAnalysisResult, TrackerConfig, TracerStyle } from '../cv/types.ts';

export type AnchorEditMode = keyof ManualAnchors | null;
export type InputSourceKind = 'idle' | 'camera' | 'video';

interface HudProps {
  sourceKind: InputSourceKind;
  onSelectCamera: () => void;
  onTurnOffCamera: () => void;
  onUploadVideo: (file: File) => void;
  config: TrackerConfig;
  onUpdateConfig: (patch: Partial<TrackerConfig>) => void;
  isRecording: boolean;
  recordingSec: number;
  onToggleRecord: () => void;
  analysisProgress: { pct: number; label: string } | null;
  analysisResult: ShotAnalysisResult | null;
  onReanalyze: () => void;
  onSaveVideo: () => void;
  exportProgress: number | null;
  settingsOpen: boolean;
  onToggleSettings: (open?: boolean) => void;
  anchorEditMode: AnchorEditMode;
  onSetAnchorEditMode: (mode: AnchorEditMode) => void;
  onClearAnchors: () => void;
  notice: string | null;
  onDismissNotice: () => void;
  localEngineLabel?: string | null;
  modelVersion: string;
}

const TRACER_COLORS = [
  { label: 'Safety Orange', value: '#ff7a00' },
  { label: 'Sky Cyan', value: '#38bdf8' },
  { label: 'Volt Yellow', value: '#facc15' },
  { label: 'Neon Green', value: '#4ade80' },
  { label: 'Crimson', value: '#fb7185' },
];

const STYLES: Array<{ label: string; value: TracerStyle }> = [
  { label: 'Line + Boxes', value: 'both' },
  { label: 'Line Only', value: 'line' },
  { label: 'Boxes Only', value: 'boxes' },
];

export function Hud({
  sourceKind,
  onSelectCamera,
  onTurnOffCamera,
  onUploadVideo,
  config,
  onUpdateConfig,
  isRecording,
  recordingSec,
  onToggleRecord,
  analysisProgress,
  analysisResult,
  onReanalyze,
  onSaveVideo,
  exportProgress,
  settingsOpen,
  onToggleSettings,
  anchorEditMode,
  onSetAnchorEditMode,
  onClearAnchors,
  notice,
  onDismissNotice,
  localEngineLabel,
  modelVersion,
}: HudProps) {
  const carryLabel =
    analysisResult?.status === 'no_ball_detected'
      ? 'No ball'
      : analysisResult?.estCarryMeters
        ? `~${analysisResult.estCarryMeters}m`
        : '—';
  const flightLabel =
    analysisResult?.status === 'no_ball_detected'
      ? '—'
      : analysisResult
        ? `${analysisResult.flightTimeSec.toFixed(2)}s`
        : '—';
  const framesLabel =
    analysisResult?.status === 'no_ball_detected'
      ? '0 pts'
      : analysisResult
        ? `${analysisResult.trackedCount} pts`
        : '—';

  return (
    <>
      {notice && (
        <div className="banner-notice">
          <span>{notice}</span>
          <button type="button" className="mini-btn" onClick={onDismissNotice}>
            OK
          </button>
        </div>
      )}

      {anchorEditMode && (
        <div className="banner-notice hint">
          <span>
            Tap on the video to set{' '}
            <strong>{anchorEditMode === 'impact' ? 'TEE' : anchorEditMode.toUpperCase()}</strong>
          </span>
          <button
            type="button"
            className="mini-btn"
            onClick={() => onSetAnchorEditMode(null)}
          >
            Done
          </button>
        </div>
      )}

      {/* 4 Outlined Stat Pills matching ui-reference-v1.jpg */}
      <section className="stats-grid" aria-label="Shot telemetry">
        <div className="stat-pill">
          <span className="stat-label">Carry</span>
          <span className="stat-value">{carryLabel}</span>
        </div>
        <div className="stat-pill">
          <span className="stat-label">Flight</span>
          <span className="stat-value">{flightLabel}</span>
        </div>
        <div className="stat-pill">
          <span className="stat-label">Frames</span>
          <span className="stat-value">{framesLabel}</span>
        </div>
        <div className="stat-pill">
          <span className="stat-label">Model</span>
          <span className="stat-value">v{modelVersion}</span>
        </div>
      </section>

      {/* Primary + Secondary Action Buttons */}
      <section className="action-row">
        {sourceKind === 'camera' ? (
          <button
            type="button"
            className={`btn-primary ${isRecording ? 'recording' : ''}`}
            onClick={onToggleRecord}
            disabled={analysisProgress !== null}
          >
            {isRecording ? `Stop (${recordingSec.toFixed(1)}s)` : 'Record Shot'}
          </button>
        ) : (
          <label className="btn-primary">
            Pick Video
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
        )}

        <button
          type="button"
          className="btn-secondary"
          onClick={onSaveVideo}
          disabled={!analysisResult || analysisProgress !== null || exportProgress !== null}
        >
          {exportProgress !== null ? `Saving ${exportProgress}%` : 'Save / Share'}
        </button>
      </section>

      {/* Compact Tools Row */}
      <nav className="tool-row" aria-label="Tracer controls">
        <button
          type="button"
          className={`tool-chip ${sourceKind === 'camera' ? 'active' : ''}`}
          onClick={sourceKind === 'camera' ? onTurnOffCamera : onSelectCamera}
        >
          {sourceKind === 'camera' ? 'Turn Off Camera' : 'Live Camera'}
        </button>

        {sourceKind === 'video' && (
          <>
            <button
              type="button"
              className={`tool-chip ${anchorEditMode === 'impact' ? 'active' : ''}`}
              onClick={() =>
                onSetAnchorEditMode(anchorEditMode === 'impact' ? null : 'impact')
              }
            >
              Tap Tee
            </button>
            <button
              type="button"
              className={`tool-chip ${anchorEditMode === 'landing' ? 'active' : ''}`}
              onClick={() =>
                onSetAnchorEditMode(anchorEditMode === 'landing' ? null : 'landing')
              }
            >
              Tap Landing
            </button>
            <button type="button" className="tool-chip" onClick={onClearAnchors}>
              Clear
            </button>
            <button
              type="button"
              className="tool-chip accent"
              onClick={onReanalyze}
              disabled={analysisProgress !== null || exportProgress !== null}
            >
              Re-Trace
            </button>
          </>
        )}

        <button
          type="button"
          className={`tool-chip ${settingsOpen ? 'active' : ''}`}
          onClick={() => onToggleSettings(!settingsOpen)}
        >
          Settings
        </button>
      </nav>

      {/* Settings & Model Modal */}
      {settingsOpen && (
        <div
          className="modal-backdrop"
          onClick={() => onToggleSettings(false)}
          role="presentation"
        >
          <section className="settings-sheet" onClick={(e) => e.stopPropagation()}>
            <div className="settings-header">
              <strong>Tracer & Model Settings</strong>
              <button
                type="button"
                className="close-btn"
                aria-label="Close settings"
                onClick={() => onToggleSettings(false)}
              >
                ✕
              </button>
            </div>

            <div className="model-meta">
              <div>
                <strong>Active Model:</strong> yolo26n_golfball (v{modelVersion})
              </div>
              <div>
                <strong>Engine:</strong> {localEngineLabel ?? 'Browser ONNX (WASM)'}
              </div>
            </div>

            <div className="setting-row">
              <span>Golfer Handedness</span>
              <div className="style-group">
                {(['right', 'left'] as const).map((h) => (
                  <button
                    key={h}
                    type="button"
                    className={`tool-chip ${(config.handedness ?? 'right') === h ? 'active' : ''}`}
                    onClick={() => onUpdateConfig({ handedness: h })}
                  >
                    {h === 'right' ? 'Right' : 'Left'}
                  </button>
                ))}
              </div>
            </div>

            <div className="setting-row">
              <span>Display Style</span>
              <div className="style-group">
                {STYLES.map((s) => (
                  <button
                    key={s.value}
                    type="button"
                    className={`tool-chip ${config.tracerStyle === s.value ? 'active' : ''}`}
                    onClick={() => onUpdateConfig({ tracerStyle: s.value })}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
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
              className="btn-primary"
              onClick={() => onToggleSettings(false)}
            >
              Done
            </button>
          </section>
        </div>
      )}
    </>
  );
}
