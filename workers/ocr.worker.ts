
import { ensureSharedArrayBufferPolyfill } from './workerUtils';

ensureSharedArrayBufferPolyfill();

import * as ocr from 'esearch-ocr';
import { getFromDB, setInDB } from '../utils/db';
import { getOrt, configureOrtEnv } from '../utils/wasmSupport';

let ocrInstance: any = null;

/**
 * Extract embedded character dictionary from ONNX model metadata (key: 'character')
 * Used by PP-OCRv6 models where characters are embedded directly in the ONNX metadata_props.
 */
function extractDictFromOnnx(buffer: ArrayBuffer): string {
    try {
        const u8 = new Uint8Array(buffer);
        const target = new TextEncoder().encode('character');
        let found = -1;
        // Search backwards from the end of the buffer where metadata_props are stored
        for (let i = u8.length - target.length; i >= 0; i--) {
            let match = true;
            for (let j = 0; j < target.length; j++) {
                if (u8[i + j] !== target[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                // Protobuf StringStringEntryProto: tag 1 (0x0a), length 9 (0x09) before 'character'
                if (i >= 2 && u8[i - 2] === 0x0a && u8[i - 1] === 0x09) {
                    found = i;
                    break;
                }
            }
        }
        if (found === -1) return '';

        // In StringStringEntryProto:
        // tag 2 (0x12) is value (string)
        let pos = found + target.length;
        if (u8[pos] === 0x12) {
            pos++;
            let len = 0;
            let shift = 0;
            while (pos < u8.length) {
                const b = u8[pos++];
                len |= (b & 0x7f) << shift;
                if ((b & 0x80) === 0) break;
                shift += 7;
            }
            if (len > 0 && pos + len <= u8.length) {
                const valBytes = u8.subarray(pos, pos + len);
                return new TextDecoder('utf-8').decode(valBytes);
            }
        }
    } catch (e) {
        console.warn('Failed to extract embedded character dictionary from ONNX metadata:', e);
    }
    return '';
}

const post = (type: string, payload: any) => self.postMessage({ type, payload });

const clampByte = (v: number): number => (v < 0 ? 0 : v > 255 ? 255 : v);

/**
 * Percentile-based Auto-Levels contrast stretching.
 * Stretches low-contrast / gray-background images into full [0, 255] dynamic range
 * while preserving anti-aliased strokes (avoiding harsh binary thresholding).
 */
function applyAutoLevelsContrast(imageData: ImageData): [number, number, number] {
    const { data, width, height } = imageData;
    const totalPixels = width * height;
    const hist = new Uint32Array(256);

    for (let i = 0; i < data.length; i += 4) {
        const luma = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
        hist[luma]++;
    }

    const lowTarget = Math.floor(totalPixels * 0.01);
    const highTarget = Math.floor(totalPixels * 0.98);

    let acc = 0;
    let pLow = 0;
    for (let i = 0; i < 256; i++) {
        acc += hist[i];
        if (acc >= lowTarget) {
            pLow = i;
            break;
        }
    }

    acc = 0;
    let pHigh = 255;
    for (let i = 0; i < 256; i++) {
        acc += hist[i];
        if (acc >= highTarget) {
            pHigh = i;
            break;
        }
    }

    const range = pHigh - pLow;
    if (range > 10 && (range < 210 || pLow > 25 || pHigh < 230)) {
        const scale = 255 / range;
        for (let i = 0; i < data.length; i += 4) {
            data[i] = clampByte(Math.round((data[i] - pLow) * scale));
            data[i + 1] = clampByte(Math.round((data[i + 1] - pLow) * scale));
            data[i + 2] = clampByte(Math.round((data[i + 2] - pLow) * scale));
        }
    }

    // Sample border pixels after contrast stretching so padding blends seamlessly
    let rSum = 0;
    let gSum = 0;
    let bSum = 0;
    let count = 0;
    const stepX = Math.max(1, Math.floor(width / 32));
    const stepY = Math.max(1, Math.floor(height / 32));

    for (let x = 0; x < width; x += stepX) {
        const topIdx = x * 4;
        const botIdx = ((height - 1) * width + x) * 4;
        rSum += data[topIdx] + data[botIdx];
        gSum += data[topIdx + 1] + data[botIdx + 1];
        bSum += data[topIdx + 2] + data[botIdx + 2];
        count += 2;
    }
    for (let y = 0; y < height; y += stepY) {
        const leftIdx = (y * width) * 4;
        const rightIdx = (y * width + (width - 1)) * 4;
        rSum += data[leftIdx] + data[rightIdx];
        gSum += data[leftIdx + 1] + data[rightIdx + 1];
        bSum += data[leftIdx + 2] + data[rightIdx + 2];
        count += 2;
    }

    if (count === 0) return [255, 255, 255];
    return [
        clampByte(Math.round(rSum / count)),
        clampByte(Math.round(gSum / count)),
        clampByte(Math.round(bSum / count)),
    ];
}

/**
 * Mild 3x3 cross sharpening applied only after upscaling small images
 * to restore thin character stroke definition without amplifying noise.
 */
function applyMildSharpen(imageData: ImageData, strength = 0.25): void {
    const { data, width, height } = imageData;
    if (width < 3 || height < 3) return;
    const src = new Uint8ClampedArray(data);
    const centerWeight = 1 + 4 * strength;
    const stride = width * 4;

    for (let y = 1; y < height - 1; y++) {
        const rowOffset = y * stride;
        for (let x = 1; x < width - 1; x++) {
            const idx = rowOffset + x * 4;
            for (let c = 0; c < 3; c++) {
                const val =
                    src[idx + c] * centerWeight -
                    (src[idx - 4 + c] + src[idx + 4 + c] + src[idx - stride + c] + src[idx + stride + c]) * strength;
                data[idx + c] = clampByte(Math.round(val));
            }
        }
    }
}

/**
 * Preprocesses input image for PaddleOCR:
 * 1. Upscales small images (short side < 800px, capped at 2.5x and maxSide <= 2200px)
 * 2. Applies Auto-Levels contrast stretching for gray/low-contrast backgrounds
 * 3. Applies mild sharpening when upscaled
 * 4. Adds seamless border padding so edge-touching text is not clipped by DBNet
 */
function preprocessForOcr(source: ImageBitmap | ImageData): {
    imageData: ImageData;
    scale: number;
    pad: number;
    origW: number;
    origH: number;
} {
    const origW = source.width;
    const origH = source.height;
    const minSide = Math.min(origW, origH);
    const maxSide = Math.max(origW, origH);

    let scale = 1;
    if (minSide > 0 && minSide < 800) {
        const targetScale = Math.min(2.5, 800 / minSide);
        const maxAllowedScale = maxSide > 0 ? Math.max(1, 2200 / maxSide) : 1;
        scale = Math.max(1, Math.min(targetScale, maxAllowedScale));
    }

    const scaledW = Math.max(1, Math.round(origW * scale));
    const scaledH = Math.max(1, Math.round(origH * scale));
    const pad = 16;

    const scaledCanvas = new OffscreenCanvas(scaledW, scaledH);
    const scaledCtx = scaledCanvas.getContext('2d');
    if (!scaledCtx) throw new Error('Worker canvas context error');

    scaledCtx.imageSmoothingEnabled = true;
    scaledCtx.imageSmoothingQuality = 'high';

    if (source instanceof ImageData) {
        const srcCanvas = new OffscreenCanvas(origW, origH);
        const srcCtx = srcCanvas.getContext('2d');
        if (!srcCtx) throw new Error('Worker source canvas context error');
        srcCtx.putImageData(source, 0, 0);
        scaledCtx.drawImage(srcCanvas, 0, 0, scaledW, scaledH);
    } else {
        scaledCtx.drawImage(source, 0, 0, scaledW, scaledH);
    }

    const scaledImageData = scaledCtx.getImageData(0, 0, scaledW, scaledH);
    const [bgR, bgG, bgB] = applyAutoLevelsContrast(scaledImageData);

    if (scale > 1.2) {
        applyMildSharpen(scaledImageData, 0.25);
    }

    scaledCtx.putImageData(scaledImageData, 0, 0);

    const paddedCanvas = new OffscreenCanvas(scaledW + pad * 2, scaledH + pad * 2);
    const paddedCtx = paddedCanvas.getContext('2d');
    if (!paddedCtx) throw new Error('Worker padded canvas context error');

    paddedCtx.fillStyle = `rgb(${bgR}, ${bgG}, ${bgB})`;
    paddedCtx.fillRect(0, 0, paddedCanvas.width, paddedCanvas.height);
    paddedCtx.drawImage(scaledCanvas, pad, pad);

    return {
        imageData: paddedCtx.getImageData(0, 0, paddedCanvas.width, paddedCanvas.height),
        scale,
        pad,
        origW,
        origH,
    };
}

/**
 * Maps OCR bounding boxes from preprocessed (padded + scaled) space back to original image coordinates.
 * Uses a WeakMap to ensure shared box references in esearch-ocr output are only transformed once.
 */
function rescaleOcrResult(result: any, scale: number, pad: number, origW: number, origH: number): any {
    if (!result || (scale === 1 && pad === 0)) return result;

    const mappedBoxes = new WeakMap<object, any>();

    const mapBox = (box: any) => {
        if (!Array.isArray(box)) return box;
        if (mappedBoxes.has(box)) return mappedBoxes.get(box);
        const rescaled = box.map((pt: any) => {
            if (!Array.isArray(pt) || pt.length < 2) return pt;
            const x = Math.max(0, Math.min(origW, (pt[0] - pad) / scale));
            const y = Math.max(0, Math.min(origH, (pt[1] - pad) / scale));
            return [x, y];
        });
        mappedBoxes.set(box, rescaled);
        return rescaled;
    };

    const mapItem = (item: any) => {
        if (!item || typeof item !== 'object') return item;
        if (item.box) {
            item.box = mapBox(item.box);
        }
        return item;
    };

    if (Array.isArray(result.src)) {
        result.src.forEach(mapItem);
    }
    if (Array.isArray(result.parragraphs)) {
        result.parragraphs.forEach(mapItem);
    }
    if (Array.isArray(result.columns)) {
        for (const col of result.columns) {
            if (col.outerBox) col.outerBox = mapBox(col.outerBox);
            if (Array.isArray(col.src)) col.src.forEach(mapItem);
            if (Array.isArray(col.parragraphs)) {
                for (const p of col.parragraphs) {
                    if (Array.isArray(p.src)) p.src.forEach(mapItem);
                    if (p.parse) mapItem(p.parse);
                }
            }
        }
    }

    return result;
}

self.onmessage = async (e: MessageEvent<any>) => {
    const { type, payload } = e.data;

    switch (type) {
        case 'load':
            try {
                const { key, detPath, recPath, dictPath } = payload;
                post('status', 'initializing');

                // Differentiate V6 from V5: V6 models (such as PP_v6_small) do not require a separate dictionary file
                const isV6 = Boolean(key && (key.toLowerCase().includes('v6') || !dictPath));

                const DET_MODEL_KEY = isV6 ? `det-model-${key}` : 'det-model';
                const REC_MODEL_KEY = `rec-model-${key}`;
                const DICT_KEY = `dict-${key}`;

                let detBuffer = await getFromDB<ArrayBuffer>(DET_MODEL_KEY);
                let recBuffer = await getFromDB<ArrayBuffer>(REC_MODEL_KEY);
                let dictText: string | undefined = undefined;

                const fetchPromises: Promise<void>[] = [];

                if (!detBuffer) {
                    fetchPromises.push(
                        fetch(detPath).then(async res => {
                            if (!res.ok) throw new Error(`HTTP ${res.status} fetching det model: ${detPath}`);
                            const b = await res.arrayBuffer();
                            detBuffer = b;
                            await setInDB(DET_MODEL_KEY, b);
                        })
                    );
                }
                if (!recBuffer) {
                    fetchPromises.push(
                        fetch(recPath).then(async res => {
                            if (!res.ok) throw new Error(`HTTP ${res.status} fetching rec model: ${recPath}`);
                            const b = await res.arrayBuffer();
                            recBuffer = b;
                            await setInDB(REC_MODEL_KEY, b);
                        })
                    );
                }

                // V5 requires fetching dictPath; V6 does not use an external dict file
                if (!isV6) {
                    dictText = await getFromDB<string>(DICT_KEY);
                    // Discard corrupted HTML cache
                    if (dictText && (dictText.includes('<!DOCTYPE') || dictText.includes('<html') || dictText.includes('id="root"'))) {
                        dictText = undefined;
                    }
                    if (!dictText && dictPath) {
                        fetchPromises.push(
                            fetch(dictPath).then(async res => {
                                if (!res.ok) throw new Error(`HTTP ${res.status} fetching dictionary: ${dictPath}`);
                                const b = await res.arrayBuffer();
                                const decoder = new TextDecoder('utf-8');
                                const text = decoder.decode(b);
                                if (text.includes('<!DOCTYPE') || text.includes('<html')) {
                                    throw new Error(`Received HTML page instead of valid dictionary from ${dictPath}`);
                                }
                                dictText = text;
                                await setInDB(DICT_KEY, dictText);
                            })
                        );
                    }
                }

                if (fetchPromises.length > 0) await Promise.all(fetchPromises);

                if (isV6) {
                    // For V6, character dictionary is embedded in the ONNX model metadata (key: 'character')
                    // Always extract directly from recBuffer to ensure it is not corrupted by stale HTML fallbacks
                    if (recBuffer) {
                        dictText = extractDictFromOnnx(recBuffer);
                    }
                    if (dictText) {
                        await setInDB(DICT_KEY, dictText);
                    } else {
                        // Fallback: check DB if valid, or empty string
                        const cached = await getFromDB<string>(DICT_KEY);
                        if (cached && !cached.includes('<!DOCTYPE') && !cached.includes('<html')) {
                            dictText = cached;
                        } else {
                            dictText = '';
                        }
                    }
                }

                const ortInstance: any = await getOrt();
                
                // Configure ONNX Runtime inside worker (high-performance WebGPU + SIMD/COI-aware WASM)
                configureOrtEnv(ortInstance);
                
                // Release any previously loaded ONNX sessions before loading a new model
                if (ocrInstance) {
                    try { await ocrInstance.det?.session?.release?.(); } catch {}
                    try { await ocrInstance.rec?.session?.release?.(); } catch {}
                    try { await ocrInstance.cls?.session?.release?.(); } catch {}
                    try { await ocrInstance.release?.(); } catch {}
                    ocrInstance = null;
                }

                // Set OCR environment for Worker (OffscreenCanvas)
                (ocr as any).setOCREnv({
                    canvas: (w: number, h: number) => new OffscreenCanvas(w, h),
                    imageData: (data: Uint8ClampedArray, w: number, h: number) => new ImageData(new Uint8ClampedArray(data), w, h)
                });

                ocrInstance = await (ocr as any).init({
                    det: { input: new Uint8Array(detBuffer!) },
                    rec: {
                        input: new Uint8Array(recBuffer!),
                        decodeDic: dictText || '',
                        optimize: { space: false },
                        on: (index: number, result: any, total: number) => {
                            const text = result.map((c: any) => c[0]?.t || '').join('');
                            if (text.trim()) {
                                post('recognize_chunk', text);
                            }
                        }
                    },
                    ort: ortInstance,
                    ortOption: {
                        executionProviders: ['webgpu', 'wasm'],
                        graphOptimizationLevel: 'all',
                    }
                });

                post('status', 'ready');
            } catch (err: any) {
                console.error('OCR Worker Load Error:', err);
                post('error', err.message || 'Initialization failed');
            }
            break;

        case 'recognize': {
            const { imageData, imageBitmap } = payload || {};
            try {
                if (!ocrInstance) {
                    post('error', 'OCR Instance not initialized');
                    return;
                }
                const sourceInput: ImageBitmap | ImageData | undefined = imageBitmap || imageData;
                if (!sourceInput) {
                    throw new Error('No input image provided to worker');
                }

                const startTime = performance.now();
                const { imageData: preparedInput, scale, pad, origW, origH } = preprocessForOcr(sourceInput);
                const rawResult = await ocrInstance.ocr(preparedInput);
                const result = rescaleOcrResult(rawResult, scale, pad, origW, origH);
                const endTime = performance.now();
                post('result', { result, time: endTime - startTime });
            } catch (err: any) {
                console.error('OCR Worker Recognition Error:', err);
                post('error', err.message || 'Recognition failed');
            } finally {
                imageBitmap?.close?.();
            }
            break;
        }
            
        case 'unload':
            if (ocrInstance) {
                try { await ocrInstance.det?.session?.release?.(); } catch {}
                try { await ocrInstance.rec?.session?.release?.(); } catch {}
                try { await ocrInstance.cls?.session?.release?.(); } catch {}
                try { await ocrInstance.release?.(); } catch {}
            }
            ocrInstance = null;
            post('status', 'uninitialized');
            break;
    }
};
