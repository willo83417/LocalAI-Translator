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

    const cleanup = useCallback(() => {
        if (workerRef.current) {
            workerRef.current.terminate();
            workerRef.current = null;
        }
    }, []);

    useEffect(() => {
        return cleanup;
    }, [cleanup]);

    const initWorker = useCallback(() => {
        //console.log('[usePaddleOcr] Initializing worker...');
        cleanup();
        const worker = new Worker(new URL('../workers/ocr.worker.ts', import.meta.url), { type: 'module' });
        
        worker.onmessage = (e) => {
            const { type, payload } = e.data;
            //console.log(`[usePaddleOcr] Worker message: ${type}`, payload);
            switch (type) {
                case 'status':
                    updateStatus(payload);
                    break;
                case 'error':
                    //console.error('[usePaddleOcr] Worker reported error:', payload);
                    setError(payload);
                    updateStatus('error');
                    if (pendingRejectRef.current) {
                        pendingRejectRef.current(new Error(payload));
                        pendingRejectRef.current = null;
                        pendingResolveRef.current = null;
                        pendingProgressRef.current = null;
                    }
                    break;
                case 'recognize_chunk':
                    if (pendingProgressRef.current) {
                        pendingProgressRef.current(payload as string);
                    }
                    break;
                case 'result':
                    if (pendingResolveRef.current) {
                        pendingResolveRef.current(payload);
                        pendingResolveRef.current = null;
                        pendingRejectRef.current = null;
                        pendingProgressRef.current = null;
                    }
                    break;
            }
        };

        worker.onerror = (err) => {
            //console.error('[usePaddleOcr] Worker terminal error:', err);
            setError('Worker error: ' + (err.message || 'Unknown error'));
            updateStatus('error');
            if (pendingRejectRef.current) {
                pendingRejectRef.current(new Error('Worker crashed'));
                pendingRejectRef.current = null;
                pendingResolveRef.current = null;
                pendingProgressRef.current = null;
            }
        };

        workerRef.current = worker;
        return worker;
    }, [cleanup, updateStatus]);

    const unloadOcr = useCallback(() => {
        //console.log('[usePaddleOcr] Unloading OCR...');
        if (workerRef.current) {
            workerRef.current.postMessage({ type: 'unload' });
        }
        updateStatus('uninitialized');
        setError(null);
    }, [updateStatus]);

    const initializeOcr = useCallback(async (modelConfig: OcrModelConfig) => {
        //console.log('[usePaddleOcr] initializeOcr called with config:', modelConfig);
        updateStatus('initializing');
        const worker = initWorker();
        worker.postMessage({ type: 'load', payload: modelConfig });
    }, [initWorker, updateStatus]);

    const recognize = useCallback(async (
        image: HTMLImageElement | HTMLCanvasElement,
        onProgress?: (chunk: string) => void
    ): Promise<{ result: EsearchOCROutput, time: number } | null> => {
        //console.log('[usePaddleOcr] recognize called, status:', statusRef.current);
        if (statusRef.current !== 'ready' || !workerRef.current) {
            //console.warn('[usePaddleOcr] recognize called but not ready. Status:', statusRef.current);
            return null;
        }

        try {
            //console.log('[usePaddleOcr] Creating ImageBitmap...');
            const imageBitmap = await createImageBitmap(image);
            //console.log('[usePaddleOcr] ImageBitmap created, sending to worker...');
            
            let timeoutId: ReturnType<typeof setTimeout> | undefined;
            return new Promise<{ result: EsearchOCROutput, time: number } | null>((resolve, reject) => {
                pendingResolveRef.current = resolve;
                pendingRejectRef.current = reject;
                if (onProgress) {
                    pendingProgressRef.current = onProgress;
                } else {
                    pendingProgressRef.current = null;
                }
                
                timeoutId = setTimeout(() => {
                    if (pendingResolveRef.current === resolve) {
                        //console.error('[usePaddleOcr] Recognition timed out after 40s');
                        pendingResolveRef.current = null;
                        pendingRejectRef.current = null;
                        pendingProgressRef.current = null;
                        reject(new Error('OCR recognition timed out'));
                    }
                }, 40000);

                if (workerRef.current) {
                    workerRef.current.postMessage(
                        { type: 'recognize', payload: { imageBitmap } }, 
                        [imageBitmap]
                    );
                } else {
                    clearTimeout(timeoutId);
                    //console.error('[usePaddleOcr] Worker ref lost during recognize');
                    reject(new Error('Worker not initialized'));
                }
            }).finally(() => {
                if (timeoutId !== undefined) {
                    clearTimeout(timeoutId);
                }
            });
        } catch (err) {
            //console.error('[usePaddleOcr] Failed to create ImageBitmap or start OCR:', err);
            return null;
        }
    }, []);

    return { status, error, recognize, initializeOcr, unloadOcr };
};
