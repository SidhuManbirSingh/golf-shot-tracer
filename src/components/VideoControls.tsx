interface VideoControlsProps {
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  playbackRate: number;
  onTogglePlay: () => void;
  onStepFrame: (deltaFrames: number) => void;
  onSeek: (timeSec: number) => void;
  onCycleSpeed: () => void;
}

function formatSec(sec: number): string {
  if (!Number.isFinite(sec)) return '0.00s';
  return `${sec.toFixed(2)}s`;
}

export function VideoControls({
  isPlaying,
  currentTime,
  duration,
  playbackRate,
  onTogglePlay,
  onStepFrame,
  onSeek,
  onCycleSpeed,
}: VideoControlsProps) {
  return (
    <div className="video-transport">
      <button type="button" className="transport-btn" onClick={() => onStepFrame(-1)}>
        -1f
      </button>
      <button type="button" className="transport-btn play" onClick={onTogglePlay}>
        {isPlaying ? 'Pause' : 'Play'}
      </button>
      <button type="button" className="transport-btn" onClick={() => onStepFrame(1)}>
        +1f
      </button>

      <input
        type="range"
        className="scrubber"
        min={0}
        max={Math.max(0.1, duration)}
        step={0.01}
        value={Math.min(currentTime, duration || 0)}
        onChange={(e) => onSeek(Number(e.target.value))}
      />

      <span className="time-readout">{formatSec(currentTime)}</span>

      <button type="button" className="transport-btn" onClick={onCycleSpeed}>
        {playbackRate}x
      </button>
    </div>
  );
}
