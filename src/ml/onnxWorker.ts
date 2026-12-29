import * as ort from 'onnxruntime-web';
import type { BBox, MlDetection } from '../cv/types.ts';

const ortBase = new URL('../ort/', self.location.href).href;
ort.env.wasm.wasmPaths = ortBase;
ort.env.wasm.simd = true;
ort.env.wasm.proxy = false;
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(4, self.navigator?.hardwareConcurrency || 2)
  : 1;

let session: ort.InferenceSession | null = null;
let inputName = 'images';
let activeEp = 'wasm';

const MODEL_SIZE = 640;

interface InitMsg {
  type: 'INIT';
  modelUrl?: string;
  modelBuffer?: ArrayBuffer;
}

interface InferMsg {
  type: 'INFER';
  requestId?: number;
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  roi: BBox;
  confThreshold?: number;
}

type WorkerInMsg = InitMsg | InferMsg;

function iou(a: BBox, b: BBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function nms(boxes: MlDetection[], iouThresh = 0.45): MlDetection[] {
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: MlDetection[] = [];
  for (const cand of sorted) {
    if (kept.every((k) => iou(k.bbox, cand.bbox) < iouThresh)) {
      kept.push(cand);
    }
  }
  return kept;
}

function preprocessRoi(
  rgba: Uint8ClampedArray,
  imgW: number,
  imgH: number,
  roi: BBox
) {
  const roiPxX = Math.max(0, Math.floor(roi.x * imgW));
  const roiPxY = Math.max(0, Math.floor(roi.y * imgH));
  const roiPxW = Math.max(16, Math.min(imgW - roiPxX, Math.ceil(roi.w * imgW)));
  const roiPxH = Math.max(16, Math.min(imgH - roiPxY, Math.ceil(roi.h * imgH)));

  const scale = Math.min(MODEL_SIZE / roiPxW, MODEL_SIZE / roiPxH);
  const newW = Math.round(roiPxW * scale);
  const newH = Math.round(roiPxH * scale);
  const padX = Math.floor((MODEL_SIZE - newW) / 2);
  const padY = Math.floor((MODEL_SIZE - newH) / 2);

  const area = MODEL_SIZE * MODEL_SIZE;
  const tensorData = new Float32Array(3 * area);
  tensorData.fill(114 / 255);

  for (let dy = 0; dy < newH; dy++) {
    const sy = Math.min(roiPxH - 1, Math.floor(dy / scale));
    const srcRow = (roiPxY + sy) * imgW;
    const dstRow = (padY + dy) * MODEL_SIZE + padX;
    for (let dx = 0; dx < newW; dx++) {
      const sx = Math.min(roiPxW - 1, Math.floor(dx / scale));
      const p = (srcRow + roiPxX + sx) * 4;
      const dstIdx = dstRow + dx;
      tensorData[dstIdx] = rgba[p] / 255;
      tensorData[area + dstIdx] = rgba[p + 1] / 255;
      tensorData[2 * area + dstIdx] = rgba[p + 2] / 255;
    }
  }

  return { tensorData, scale, padX, padY, roiPxX, roiPxY, roiPxW, roiPxH };
}

function mapBoxToFullFrame(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  prep: ReturnType<typeof preprocessRoi>,
  imgW: number,
  imgH: number
): BBox {
  const rx1 = (x1 - prep.padX) / prep.scale;
  const ry1 = (y1 - prep.padY) / prep.scale;
  const rx2 = (x2 - prep.padX) / prep.scale;
  const ry2 = (y2 - prep.padY) / prep.scale;

  const fx1 = Math.max(0, Math.min(1, (prep.roiPxX + rx1) / imgW));
  const fy1 = Math.max(0, Math.min(1, (prep.roiPxY + ry1) / imgH));
  const fx2 = Math.max(0, Math.min(1, (prep.roiPxX + rx2) / imgW));
  const fy2 = Math.max(0, Math.min(1, (prep.roiPxY + ry2) / imgH));

  return {
    x: fx1,
    y: fy1,
    w: Math.max(0.001, fx2 - fx1),
    h: Math.max(0.001, fy2 - fy1),
  };
}

function decodeYoloOutput(
  output: ort.Tensor,
  prep: ReturnType<typeof preprocessRoi>,
  imgW: number,
  imgH: number,
  confThreshold: number
): MlDetection[] {
  const data = output.data as Float32Array;
  const dims = output.dims;
  const raw: MlDetection[] = [];

  if (dims.length === 3 && dims[2] === 6) {
    const n = dims[1];
    for (let i = 0; i < n; i++) {
      const off = i * 6;
      const score = data[off + 4];
      const classId = Math.round(data[off + 5]);
      if (score < confThreshold) continue;
      if (classId !== 0 && classId !== 32) continue;
      const bbox = mapBoxToFullFrame(
        data[off],
        data[off + 1],
        data[off + 2],
        data[off + 3],
        prep,
        imgW,
        imgH
      );
      raw.push({
        bbox,
        centroid: { x: bbox.x + bbox.w * 0.5, y: bbox.y + bbox.h * 0.5 },
        confidence: score,
        classId,
      });
    }
    return raw.sort((a, b) => b.confidence - a.confidence);
  }

  if (dims.length === 3 && dims[1] < dims[2]) {
    const channels = dims[1];
    const numBoxes = dims[2];
    const numClasses = channels - 4;
    const targetClasses = numClasses === 1 ? [0] : [0, 32];

    for (let i = 0; i < numBoxes; i++) {
      let bestScore = 0;
      let bestClass = 0;
      for (const c of targetClasses) {
        if (c >= numClasses) continue;
        const s = data[(4 + c) * numBoxes + i];
        if (s > bestScore) {
          bestScore = s;
          bestClass = c;
        }
      }
      if (bestScore < confThreshold) continue;

      const cx = data[0 * numBoxes + i];
      const cy = data[1 * numBoxes + i];
      const w = data[2 * numBoxes + i];
      const h = data[3 * numBoxes + i];

      const bbox = mapBoxToFullFrame(
        cx - w * 0.5,
        cy - h * 0.5,
        cx + w * 0.5,
        cy + h * 0.5,
        prep,
        imgW,
        imgH
      );
      raw.push({
        bbox,
        centroid: { x: bbox.x + bbox.w * 0.5, y: bbox.y + bbox.h * 0.5 },
        confidence: bestScore,
        classId: bestClass,
      });
    }
    return nms(raw);
  }

  return raw;
}

self.onmessage = async (event: MessageEvent<WorkerInMsg>) => {
  const msg = event.data;

  if (msg.type === 'INIT') {
    try {
      const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
      const providers: ort.InferenceSession.ExecutionProviderConfig[] = hasWebGpu
        ? ['webgpu', 'wasm']
        : ['wasm'];

      const source = msg.modelBuffer ? new Uint8Array(msg.modelBuffer) : msg.modelUrl;
      if (!source) {
        throw new Error('No model URL or buffer provided');
      }

      try {
        session = await ort.InferenceSession.create(source as string, {
          executionProviders: providers,
          graphOptimizationLevel: 'all',
        });
        activeEp = hasWebGpu ? 'webgpu' : 'wasm';
      } catch {
        session = await ort.InferenceSession.create(source as string, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        activeEp = 'wasm';
      }

      inputName = session.inputNames[0] || 'images';
      self.postMessage({ type: 'READY', backend: activeEp });
    } catch (err) {
      self.postMessage({
        type: 'ERROR',
        error: err instanceof Error ? err.message : 'Failed to initialize ONNX session',
      });
    }
    return;
  }

  if (msg.type === 'INFER') {
    if (!session) {
      self.postMessage({ type: 'DETECTIONS', requestId: msg.requestId, detections: [], inferMs: 0 });
      return;
    }

    let inputTensor: ort.Tensor | null = null;
    let outputs: ort.InferenceSession.ReturnType | null = null;
    try {
      const t0 = performance.now();
      const prep = preprocessRoi(msg.rgba, msg.width, msg.height, msg.roi);
      inputTensor = new ort.Tensor('float32', prep.tensorData, [1, 3, MODEL_SIZE, MODEL_SIZE]);
      outputs = await session.run({ [inputName]: inputTensor });
      const firstKey = session.outputNames[0] || Object.keys(outputs)[0];
      const detections = decodeYoloOutput(
        outputs[firstKey],
        prep,
        msg.width,
        msg.height,
        msg.confThreshold ?? 0.20
      );
      const inferMs = performance.now() - t0;

      self.postMessage({
        type: 'DETECTIONS',
        requestId: msg.requestId,
        detections,
        inferMs,
      });
    } catch (err) {
      self.postMessage({
        type: 'ERROR',
        requestId: msg.requestId,
        error: err instanceof Error ? err.message : 'ONNX inference failed',
      });
    } finally {
      inputTensor?.dispose();
      if (outputs) {
        for (const tensor of Object.values(outputs)) {
          tensor?.dispose();
        }
      }
    }
  }
};
