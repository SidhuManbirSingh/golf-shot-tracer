import type { ManualAnchors, ShotAnalysisResult, TrackerConfig } from '../cv/types.ts';

export const LOCAL_API_BASE =
  typeof window !== 'undefined' && window.location.port === '8000'
    ? ''
    : 'http://127.0.0.1:8000';

export interface LocalBackendStatus {
  available: boolean;
  provider: string | null;
}

export interface LocalTraceResponse {
  analysis: ShotAnalysisResult;
  tracedVideoUrl: string;
  provider: string;
  elapsedMs: number;
}

export async function checkLocalBackend(): Promise<LocalBackendStatus> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 1200);
  try {
    const res = await fetch(`${LOCAL_API_BASE}/health`, {
      method: 'GET',
      signal: controller.signal,
    });
    if (!res.ok) return { available: false, provider: null };
    const data = (await res.json()) as { status?: string; provider?: string };
    return {
      available: data.status === 'ok',
      provider: data.provider ?? null,
    };
  } catch {
    return { available: false, provider: null };
  } finally {
    window.clearTimeout(timer);
  }
}

export async function traceWithLocalBackend(
  file: File,
  anchors: ManualAnchors,
  config: TrackerConfig
): Promise<LocalTraceResponse> {
  const form = new FormData();
  form.append('file', file);
  if (anchors.impact) {
    form.append('tee_x', anchors.impact.x.toString());
    form.append('tee_y', anchors.impact.y.toString());
  }
  if (anchors.landing) {
    form.append('landing_x', anchors.landing.x.toString());
    form.append('landing_y', anchors.landing.y.toString());
  }
  form.append('tracer_color', config.tracerColor);
  form.append('tracer_style', config.tracerStyle);
  form.append('handedness', config.handedness ?? 'right');

  const res = await fetch(`${LOCAL_API_BASE}/trace`, {
    method: 'POST',
    body: form,
  });
  if (!res.ok) {
    let detail = `Local tracer failed (${res.status})`;
    try {
      const errJson = (await res.json()) as { detail?: string };
      if (errJson.detail) detail = errJson.detail;
    } catch {
      // ignore json parse failure
    }
    throw new Error(detail);
  }

  const data = (await res.json()) as LocalTraceResponse;
  return {
    ...data,
    tracedVideoUrl: data.tracedVideoUrl.startsWith('http')
      ? data.tracedVideoUrl
      : `${LOCAL_API_BASE}${data.tracedVideoUrl}`,
  };
}
