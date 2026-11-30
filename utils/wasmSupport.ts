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

/**
 * Configures Transformers.js ONNX WASM backend to use `.jspi` when JSPI is supported
 * to reduce WASM memory usage, leaving its default (`.asyncify`) intact otherwise.
 */
export function configureTransformersWasm(env: any): boolean {
    const jspi = isJspiSupported();
    if (jspi && env?.backends?.onnx?.wasm) {
        const base = (typeof import.meta !== 'undefined' && (import.meta as any).env?.BASE_URL) || '/';
        env.backends.onnx.wasm.wasmPaths = {
            wasm: `${base}assets/wasm/ort-wasm-simd-threaded.jspi.wasm`,
            mjs: `${base}assets/wasm/ort-wasm-simd-threaded.jspi.mjs`,
        };
    }
    return jspi;
}
