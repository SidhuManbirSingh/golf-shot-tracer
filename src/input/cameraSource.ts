export interface CameraSession {
  stream: MediaStream;
  actualFps: number;
  width: number;
  height: number;
  stop: () => void;
}

/**
 * Starts the rear camera with iOS Safari-safe playsinline + 60 fps ideal constraints.
 */
export async function startRearCamera(video: HTMLVideoElement): Promise<CameraSession> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      'Camera API unavailable. Ensure you are on HTTPS (or localhost) in Safari.'
    );
  }

  const constraints: MediaStreamConstraints = {
    audio: false,
    video: {
      facingMode: { ideal: 'environment' },
      width: { ideal: 1280 },
      height: { ideal: 720 },
      frameRate: { ideal: 60, min: 24 },
    },
  };

  const stream = await navigator.mediaDevices.getUserMedia(constraints);
  video.srcObject = stream;
  video.playsInline = true;
  video.muted = true;
  video.autoplay = true;
  video.setAttribute('playsinline', 'true');
  video.setAttribute('webkit-playsinline', 'true');

  await video.play();

  const track = stream.getVideoTracks()[0];
  const settings = track?.getSettings() ?? {};

  return {
    stream,
    actualFps: settings.frameRate ?? 30,
    width: settings.width ?? video.videoWidth,
    height: settings.height ?? video.videoHeight,
    stop: () => {
      for (const t of stream.getTracks()) {
        t.stop();
      }
      if (video.srcObject === stream) {
        video.srcObject = null;
      }
    },
  };
}
