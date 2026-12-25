import type { BBox, MlDetection } from '../cv/types.ts';

export type MlStatus = 'idle' | 'loading' | 'ready' | 'error';

export class MlDetectorClient {
  private worker: Worker | null = null;
  private status: MlStatus = 'idle';
  private backend = 'none';
  private lastError = '';
  private nextRequestId = 1;
  private pending = new Map<number, (dets: MlDetection[]) => void>();
  private readyWaiters: Array<(ok: boolean) => void> = [];
  private onStatusChange?: (status: MlStatus, backend: string, error?: string) => void;

  constructor(onStatusChange?: (status: MlStatus, backend: string, error?: string) => void) {
    this.onStatusChange = onStatusChange;
  }

  public getStatus(): MlStatus {
    return this.status;
  }

  public getBackend(): string {
    return this.backend;
  }

  public getLastError(): string {
    return this.lastError;
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./onnxWorker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onerror = (err) => {
        this.status = 'error';
        this.lastError = err.message || 'Worker failed to load';
        this.onStatusChange?.(this.status, this.backend, this.lastError);
        for (const resolve of this.pending.values()) resolve([]);
        this.pending.clear();
        for (const w of this.readyWaiters.splice(0)) w(false);
      };
      this.worker.onmessage = (e: MessageEvent) => {
        const msg = e.data;
        if (msg.type === 'READY') {
          this.status = 'ready';
          this.backend = msg.backend || 'wasm';
          this.onStatusChange?.(this.status, this.backend);
          for (const w of this.readyWaiters.splice(0)) w(true);
        } else if (msg.type === 'DETECTIONS') {
          if (typeof msg.requestId === 'number') {
            const resolve = this.pending.get(msg.requestId);
            if (resolve) {
              this.pending.delete(msg.requestId);
              resolve(msg.detections || []);
            }
          }
        } else if (msg.type === 'ERROR') {
          if (typeof msg.requestId === 'number') {
            const resolve = this.pending.get(msg.requestId);
            if (resolve) {
              this.pending.delete(msg.requestId);
              resolve([]);
            }
            return;
          }
          this.status = 'error';
          this.lastError = msg.error || 'Unknown ONNX error';
          this.onStatusChange?.(this.status, this.backend, this.lastError);
          for (const w of this.readyWaiters.splice(0)) w(false);
        }
      };
    }
    return this.worker;
  }

  public loadFromUrl(modelUrl: string): void {
    const w = this.ensureWorker();
    this.status = 'loading';
    this.onStatusChange?.('loading', this.backend);
    w.postMessage({ type: 'INIT', modelUrl });
  }

  public waitUntilReady(timeoutMs = 15000): Promise<boolean> {
    if (this.status === 'ready') return Promise.resolve(true);
    if (this.status === 'error') return Promise.resolve(false);
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve(false), timeoutMs);
      this.readyWaiters.push((ok) => {
        clearTimeout(timer);
        resolve(ok);
      });
    });
  }

  /**
   * Awaits exact cropped-ROI inference for offline frame-by-frame shot analysis.
   */
  public detectRoi(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    roi: BBox,
    confThreshold = 0.08
  ): Promise<MlDetection[]> {
    if (this.status !== 'ready' || !this.worker) {
      return Promise.resolve([]);
    }
    const requestId = this.nextRequestId++;
    const copy = new Uint8ClampedArray(rgba);
    return new Promise((resolve) => {
      this.pending.set(requestId, resolve);
      this.worker!.postMessage(
        {
          type: 'INFER',
          requestId,
          rgba: copy,
          width,
          height,
          roi,
          confThreshold,
        },
        [copy.buffer]
      );
    });
  }

  public dispose(): void {
    for (const resolve of this.pending.values()) resolve([]);
    this.pending.clear();
    this.worker?.terminate();
    this.worker = null;
    this.status = 'idle';
  }
}
