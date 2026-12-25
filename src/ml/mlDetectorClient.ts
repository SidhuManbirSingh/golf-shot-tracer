import type { BBox, MlDetection } from '../cv/types.ts';

export type MlStatus = 'idle' | 'loading' | 'ready' | 'error';

export class MlDetectorClient {
  private worker: Worker | null = null;
  private status: MlStatus = 'idle';
  private backend = 'none';
  private lastError = '';
  private inFlight = false;
  private latestDetections: MlDetection[] = [];
  private lastInferMs = 0;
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

  public getLatestDetections(): MlDetection[] {
    return this.latestDetections;
  }

  public getLastInferMs(): number {
    return this.lastInferMs;
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL('./onnxWorker.ts', import.meta.url), {
        type: 'module',
      });
      this.worker.onmessage = (e: MessageEvent) => {
        const msg = e.data;
        if (msg.type === 'READY') {
          this.status = 'ready';
          this.backend = msg.backend || 'wasm';
          this.onStatusChange?.(this.status, this.backend);
        } else if (msg.type === 'DETECTIONS') {
          this.inFlight = false;
          this.latestDetections = msg.detections || [];
          this.lastInferMs = msg.inferMs || 0;
        } else if (msg.type === 'ERROR') {
          this.inFlight = false;
          this.status = 'error';
          this.lastError = msg.error || 'Unknown ONNX error';
          this.onStatusChange?.(this.status, this.backend, this.lastError);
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

  public async loadFromFile(file: File): Promise<void> {
    const w = this.ensureWorker();
    this.status = 'loading';
    this.onStatusChange?.('loading', this.backend);
    const buf = await file.arrayBuffer();
    w.postMessage({ type: 'INIT', modelBuffer: buf }, [buf]);
  }

  public submitFrame(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    roi: BBox,
    confThreshold = 0.25
  ): void {
    if (this.status !== 'ready' || this.inFlight || !this.worker) return;
    this.inFlight = true;
    const copy = new Uint8ClampedArray(rgba);
    this.worker.postMessage(
      {
        type: 'INFER',
        rgba: copy,
        width,
        height,
        roi,
        confThreshold,
      },
      [copy.buffer]
    );
  }

  public dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.status = 'idle';
    this.inFlight = false;
    this.latestDetections = [];
  }
}
