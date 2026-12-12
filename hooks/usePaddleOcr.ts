import { useState, useCallback, useRef, useEffect } from 'react';
import type { OcrEngineStatus, EsearchOCROutput, OcrModelConfig } from '../types';

export const usePaddleOcr = () => {
    const workerRef = useRef<Worker | null>(null);
    const [status, setStatus] = useState<OcrEngineStatus>('uninitialized');
    const statusRef = useRef<OcrEngineStatus>('uninitialized');
    const [error, setError] = useState<string | null>(null);

    const updateStatus = useCallback((nextStatus: OcrEngineStatus) => {
        statusRef.current = nextStatus;
        setStatus(nextStatus);
    }, []);
    
    // Use refs for callbacks to avoid stale closures in worker event listener
    const pendingResolveRef = useRef<((value: any) => void) | null>(null);
    const pendingRejectRef = useRef<((reason?: any) => void) | null>(null);
    const pendingProgressRef = useRef<((chunk: string) => void) | null>(null);
    const timeoutIdRef = useRef<ReturnType<typeof setTimeout> | null>(null);

    const clearPendingRequest = useCallback((rejectReason?: Error) => {
        if (timeoutIdRef.current !== null) {
            clearTimeout(timeoutIdRef.current);
            timeoutIdRef.current = null;
        }
        const rejectFn = pendingRejectRef.current;
        pendingResolveRef.current = null;
        pendingRejectRef.current = null;
        pendingProgressRef.current = null;
        if (rejectReason && rejectFn) {
            rejectFn(rejectReason);
        }
    }, []);

    const cleanup = useCallback(() => {
        clearPendingRequest(new Error('OCR worker terminated'));
        if (workerRef.current) {
            workerRef.current.terminate();
            workerRef.current = null;
        }
    }, [clearPendingRequest]);

    useEffect(() => {
        return cleanup;
    }, [cleanup]);

    const initWorker = useCallback(() => {
        cleanup();
        const worker = new Worker(new URL('../workers/ocr.worker.ts', import.meta.url), { type: 'module' });
        
        worker.onmessage = (e) => {
            const { type, payload } = e.data;
            switch (type) {
                case 'status':
                    updateStatus(payload);
                    break;
                case 'error':
                    setError(payload);
                    updateStatus('error');
                    clearPendingRequest(new Error(payload));
                    break;
                case 'recognize_chunk':
                    if (pendingProgressRef.current) {
                        pendingProgressRef.current(payload as string);
                    }
                    break;
                case 'result': {
                    const resolveFn = pendingResolveRef.current;
                    clearPendingRequest();
                    if (resolveFn) {
                        resolveFn(payload);
                    }
                    break;
                }
            }
        };

        worker.onerror = (err) => {
            setError('Worker error: ' + (err.message || 'Unknown error'));
            updateStatus('error');
            clearPendingRequest(new Error('Worker crashed'));
        };

        workerRef.current = worker;
        return worker;
    }, [cleanup, clearPendingRequest, updateStatus]);

    const unloadOcr = useCallback(() => {
        clearPendingRequest(new Error('OCR unloaded'));
        if (workerRef.current) {
            workerRef.current.postMessage({ type: 'unload' });
        }
        updateStatus('uninitialized');
        setError(null);
    }, [clearPendingRequest, updateStatus]);

    const initializeOcr = useCallback(async (modelConfig: OcrModelConfig) => {
        updateStatus('initializing');
        const worker = initWorker();
        worker.postMessage({ type: 'load', payload: modelConfig });
    }, [initWorker, updateStatus]);

    const recognize = useCallback(async (
        image: HTMLImageElement | HTMLCanvasElement,
        onProgress?: (chunk: string) => void
    ): Promise<{ result: EsearchOCROutput, time: number } | null> => {
        if (statusRef.current !== 'ready' || !workerRef.current) {
            return null;
        }

        let imageBitmap: ImageBitmap | null = null;
        try {
            imageBitmap = await createImageBitmap(image);

            if (!workerRef.current) {
                imageBitmap.close();
                return null;
            }

            // Reject any stale in-flight request before registering a new one
            clearPendingRequest(new Error('Superseded by newer OCR recognition request'));

            return await new Promise<{ result: EsearchOCROutput, time: number } | null>((resolve, reject) => {
                pendingResolveRef.current = resolve;
                pendingRejectRef.current = reject;
                pendingProgressRef.current = onProgress || null;

                timeoutIdRef.current = setTimeout(() => {
                    if (pendingResolveRef.current === resolve) {
                        clearPendingRequest(new Error('OCR recognition timed out'));
                    }
                }, 40000);

                if (workerRef.current && imageBitmap) {
                    const bitmapToTransfer = imageBitmap;
                    imageBitmap = null; // Ownership transferred to worker
                    workerRef.current.postMessage(
                        { type: 'recognize', payload: { imageBitmap: bitmapToTransfer } },
                        [bitmapToTransfer]
                    );
                } else {
                    imageBitmap?.close();
                    imageBitmap = null;
                    clearPendingRequest(new Error('Worker not initialized'));
                }
            });
        } catch {
            imageBitmap?.close();
            return null;
        }
    }, [clearPendingRequest]);

    return { status, error, recognize, initializeOcr, unloadOcr };
};
