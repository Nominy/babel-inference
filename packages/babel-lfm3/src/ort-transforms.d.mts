import type { Plugin } from 'esbuild';

/** SHA-256 of the exact upstream onnxruntime-web 1.30.0 dist/ort.webgpu.min.mjs the transform was validated on. */
export const ORT_LFM3_WEBGPU_ENTRY_SHA256: string;
/** The transformed entry source (graph-capture IO rebind fix); throws on other upstream bytes. */
export function transformOrtLfm3WebGpuEntry(source: string): string;
/** esbuild plugin serving the transformed ORT 1.30 WebGPU entry; required by bundles of `@nominy/babel-lfm3/ort-webgpu`. */
export function ortLfm3BuildPlugin(): Plugin;
