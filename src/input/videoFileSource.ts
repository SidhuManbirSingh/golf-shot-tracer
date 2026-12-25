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
  video.src = objectUrl;
  video.playsInline = true;
  video.muted = true;
  video.loop = true;
  video.setAttribute('playsinline', 'true');

  await new Promise<void>((resolve, reject) => {
    const onLoaded = () => {
      cleanup();
      resolve();
    };
    const onErr = () => {
      cleanup();
      reject(new Error('Could not decode selected video file.'));
    };
    const cleanup = () => {
      video.removeEventListener('loadedmetadata', onLoaded);
      video.removeEventListener('error', onErr);
    };
    video.addEventListener('loadedmetadata', onLoaded);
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
