import type * as OrtType from 'onnxruntime-web/webgpu';

/**
 * Detects whether the current browser/worker environment supports
 * WebAssembly JavaScript Promise Integration (JSPI).
 */
export function isJspiSupported(): boolean {
    return (
        typeof WebAssembly !== 'undefined' &&
        typeof (WebAssembly as any).Suspending === 'function' &&
        typeof (WebAssembly as any).promising === 'function'
    );
}

let ortPromise: Promise<typeof OrtType> | null = null;

/**
 * Dynamically loads `onnxruntime-web/jspi` when JSPI is supported,
 * falling back to `onnxruntime-web/webgpu` (`.asyncify`) otherwise.
 */
export function getOrt(): Promise<typeof OrtType> {
    if (!ortPromise) {
        ortPromise = (
            isJspiSupported()
                ? import('onnxruntime-web/jspi')
                : import('onnxruntime-web/webgpu')
        ).then((mod: any) => mod.default || mod);
    }
    return ortPromise;
}

export const ORT_131_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';

/**
 * Configures an `onnxruntime-web` (1.31.1) instance with optimal WebGPU/WASM settings
 * inside a Web Worker.
 */
export function configureOrtEnv(ort: any): void {
    if (!ort?.env) return;
    if (ort.env.wasm) {
        ort.env.wasm.wasmPaths = ORT_131_CDN_BASE;
        ort.env.wasm.simd = true;
        // Only enable multi-threaded WASM when Cross-Origin Isolation (SharedArrayBuffer) is active.
        const isIsolated = typeof self !== 'undefined' && Boolean((self as any).crossOriginIsolated);
        const hc = typeof navigator !== 'undefined' ? (navigator.hardwareConcurrency || 4) : 4;
        ort.env.wasm.numThreads = isIsolated ? Math.min(4, hc) : 1;
    }
    if (ort.env.webgpu) {
        ort.env.webgpu.powerPreference = 'high-performance';
    }
    ort.env.debug = false;
    ort.env.logLevel = 'fatal';
}

/**
 * Configures Transformers.js ONNX WASM backend to use `.jspi` when JSPI is supported
 * to reduce WASM memory usage, leaving its default (`.asyncify`) intact otherwise.
 * Also sets WebGPU powerPreference to 'high-performance'.
 */
export function configureTransformersWasm(env: any): boolean {
    const jspi = isJspiSupported();
    if (env?.backends?.onnx) {
        if (jspi && env.backends.onnx.wasm) {
            const base = (typeof import.meta !== 'undefined' && (import.meta as any).env?.BASE_URL) || '/';
            env.backends.onnx.wasm.wasmPaths = {
                wasm: `${base}assets/wasm/ort-wasm-simd-threaded.jspi.wasm`,
                mjs: `${base}assets/wasm/ort-wasm-simd-threaded.jspi.mjs`,
            };
        }
        if (env.backends.onnx.webgpu) {
            env.backends.onnx.webgpu.powerPreference = 'high-performance';
        } else {
            env.backends.onnx.webgpu = { powerPreference: 'high-performance' };
        }
    }
    return jspi;
}
