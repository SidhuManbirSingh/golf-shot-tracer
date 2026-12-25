import { copyFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const rootDir = resolve(__dirname, '..');
const srcDir = join(rootDir, 'node_modules', 'onnxruntime-web', 'dist');
const outDir = join(rootDir, 'public', 'ort');

if (!existsSync(srcDir)) {
  console.log('[copy-ort-wasm] onnxruntime-web/dist not found yet, skipping.');
  process.exit(0);
}

mkdirSync(outDir, { recursive: true });

const entries = readdirSync(srcDir);
let copied = 0;
for (const file of entries) {
  if (/^ort-wasm.*\.(wasm|mjs)$/.test(file)) {
    copyFileSync(join(srcDir, file), join(outDir, file));
    copied++;
  }
}

console.log(`[copy-ort-wasm] Copied ${copied} ONNX Runtime WASM assets to public/ort/.`);
