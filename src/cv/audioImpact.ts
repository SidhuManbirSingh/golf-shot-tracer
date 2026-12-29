import type { ImpactSource } from './types.ts';

export interface AudioImpactResult {
  impactTimeSec: number | null;
  confidence: number;
  impactSource: ImpactSource;
}

/**
 * Detects driver impact `t0` from a video/audio Blob using a 1–5 kHz bandpass
 * transient RMS energy spike detector. Degrades cleanly to `motion_fallback`
 * when audio is missing, silent, or unsupported.
 */
export async function detectAudioImpact(
  file: File | Blob | null
): Promise<AudioImpactResult> {
  if (!file || typeof window === 'undefined') {
    return { impactTimeSec: null, confidence: 0, impactSource: 'motion_fallback' };
  }

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  const OfflineCtx =
    window.OfflineAudioContext ||
    (window as unknown as { webkitOfflineAudioContext?: typeof OfflineAudioContext })
      .webkitOfflineAudioContext;

  if (!AudioCtx || !OfflineCtx) {
    return { impactTimeSec: null, confidence: 0, impactSource: 'motion_fallback' };
  }

  let ctx: AudioContext | null = null;
  try {
    const rawBuf = await file.arrayBuffer();
    if (rawBuf.byteLength < 1024) {
      return { impactTimeSec: null, confidence: 0, impactSource: 'motion_fallback' };
    }

    ctx = new AudioCtx();
    const decoded = await ctx.decodeAudioData(rawBuf.slice(0));
    if (decoded.length < 160 || decoded.duration <= 0.1) {
      return { impactTimeSec: null, confidence: 0, impactSource: 'motion_fallback' };
    }

    const offline = new OfflineCtx(1, decoded.length, decoded.sampleRate);
    const src = offline.createBufferSource();
    src.buffer = decoded;

    // 1–5 kHz bandpass centered at ~2.6 kHz (Q ≈ 0.7) isolates sharp driver strike crack
    const bandpass = offline.createBiquadFilter();
    bandpass.type = 'bandpass';
    bandpass.frequency.value = 2600;
    bandpass.Q.value = 0.7;

    src.connect(bandpass);
    bandpass.connect(offline.destination);
    src.start(0);

    const rendered = await offline.startRendering();
    const samples = rendered.getChannelData(0);
    const winSamples = Math.max(64, Math.round(decoded.sampleRate * 0.015));
    const stepSamples = Math.max(32, Math.round(winSamples / 2));

    const rmsList: Array<{ t: number; rms: number }> = [];
    for (let start = 0; start + winSamples <= samples.length; start += stepSamples) {
      let sumSq = 0;
      for (let i = start; i < start + winSamples; i++) {
        const s = samples[i];
        sumSq += s * s;
      }
      const rms = Math.sqrt(sumSq / winSamples);
      rmsList.push({ t: (start + winSamples * 0.5) / decoded.sampleRate, rms });
    }

    if (rmsList.length < 6) {
      return { impactTimeSec: null, confidence: 0, impactSource: 'motion_fallback' };
    }

    const sortedRms = rmsList.map((r) => r.rms).sort((a, b) => a - b);
    const medianRms = Math.max(1e-6, sortedRms[Math.floor(sortedRms.length * 0.5)]);

    let bestPeak = 0;
    let bestTime = 0;
    for (const item of rmsList) {
      if (item.rms > bestPeak) {
        bestPeak = item.rms;
        bestTime = item.t;
      }
    }

    const ratio = bestPeak / medianRms;
    if (bestPeak >= 0.015 && ratio >= 4.5) {
      const confidence = Math.min(0.99, Math.max(0.5, (ratio - 4.0) / 16.0 + 0.5));
      return { impactTimeSec: bestTime, confidence, impactSource: 'audio' };
    }

    return { impactTimeSec: null, confidence: 0, impactSource: 'motion_fallback' };
  } catch {
    return { impactTimeSec: null, confidence: 0, impactSource: 'motion_fallback' };
  } finally {
    if (ctx && ctx.state !== 'closed') {
      ctx.close().catch(() => {});
    }
  }
}
