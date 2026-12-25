export interface VideoFileSession {
  objectUrl: string;
  dispose: () => void;
}

export async function loadVideoFile(
  video: HTMLVideoElement,
  file: File
): Promise<VideoFileSession> {
  const objectUrl = URL.createObjectURL(file);
  video.srcObject = null;
  video.preload = 'auto';
  video.src = objectUrl;
  video.playsInline = true;
  video.muted = true;
  video.loop = true;
  video.setAttribute('playsinline', 'true');

  await new Promise<void>((resolve, reject) => {
    if (video.readyState >= 2) {
      resolve();
      return;
    }

    let metaTimer: number | null = null;
    const cleanup = () => {
      video.removeEventListener('loadeddata', onReady);
      video.removeEventListener('loadedmetadata', onMeta);
      video.removeEventListener('error', onErr);
      if (metaTimer !== null) window.clearTimeout(metaTimer);
    };
    const onReady = () => {
      cleanup();
      resolve();
    };
    const onMeta = () => {
      // Fallback if browser delays loadeddata until play/seek
      metaTimer = window.setTimeout(() => {
        cleanup();
        resolve();
      }, 600);
    };
    const onErr = () => {
      cleanup();
      reject(new Error('Could not decode selected video file.'));
    };

    video.addEventListener('loadeddata', onReady);
    video.addEventListener('loadedmetadata', onMeta);
    video.addEventListener('error', onErr);
  });

  return {
    objectUrl,
    dispose: () => {
      video.pause();
      if (video.src === objectUrl) {
        video.removeAttribute('src');
        video.load();
      }
      URL.revokeObjectURL(objectUrl);
    },
  };
}
