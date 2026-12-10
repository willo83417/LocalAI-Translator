// Polyfill SharedArrayBuffer if not defined in worker scope
if (typeof (globalThis as any).SharedArrayBuffer === 'undefined') {
    (globalThis as any).SharedArrayBuffer = ArrayBuffer;
}

import type * as OrtType from 'onnxruntime-web/webgpu';
import { toTraditionalChinese, isTraditionalChinese } from '../utils/chineseConverter';
import { getOrt, configureOrtEnv } from '../utils/wasmSupport';

let ort: typeof OrtType;

const PROMPT_MAP: Record<string, string> = {
    'zh-TW': '請使用(zh-Hant)繁體中文輸出。',
    'zh-HK': '請使用(zh-Hant-HK)香港繁體中文輸出。',
    'zh-Hans': '请使用(zh-Hans)简体中文输出。'
};

interface WorkerMessage {
    type: 'load' | 'transcribe' | 'unload' | 'cancel';
    payload?: any;
}

interface AppMessage {
    type: 'log' | 'transcription' | 'transcription-partial' | 'loaded' | 'error' | 'progress' | 'unloaded';
    payload: any;
}

const post = (message: AppMessage) => self.postMessage(message);

const CACHE_NAME = 'qwen3-asr-0.6b-onnx';
const HF_BASE_URL = 'https://huggingface.co/jiangzhuo9357/Qwen3-ASR-0.6B-ONNX/resolve/main/';

// Approximate byte sizes for progress estimation
const FILE_SIZES: Record<string, number> = {
    'prompt_config.json': 2578,
    'mel_filters.json': 132427,
    'tokenizer.json': 11429377,
    'tokenizer_config.json': 12488,
    'embed_scales.f32.bin': 607744,
    'embed_tokens.int8.bin': 155582464,
    // q4f16 files
    'encoder.fp16.onnx': 376261247,
    'decoder_init.q4f16.onnx': 348427,
    'decoder_step.q4f16.onnx': 350380,
    'decoder_weights.q4f16.data': 344670208,
    // q4 files
    'encoder.onnx': 745766355,
    'decoder_init.int4.onnx': 353078,
    'decoder_step.int4.onnx': 354803,
    'decoder_weights.int4.data': 382035968,
};


// Fixed static 3.0-second mel frame window (300 frames = 3 * CONV_WINDOW(100) = 48,000 samples).
// Locking EVERY encoder & decoder_init execution to T = 300 guarantees 100% WebGPU shader cache hits
// on Mobile (Adreno/Mali) so shaders compiled during warmup are never recompiled during live speech!
const STATIC_MEL_FRAMES = 300;
const MAX_SEGMENT_SAMPLES = STATIC_MEL_FRAMES * 160; // 48,000 samples (3.0s)

// ─── Half-precision float utilities (IEEE 754 binary16) ─────────────────────────
const hasFloat16Array = typeof (globalThis as any).Float16Array !== 'undefined';

// Precomputed 65,536-entry FP16 -> FP32 lookup table for instant O(1) conversion
// and zero-allocation argmax over 151,936 vocab logits on Mobile!
const F16_TO_F32_TABLE = (() => {
    const tbl = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
        const s = h & 0x8000 ? -1 : 1;
        const e = (h >> 10) & 0x1f;
        const f = h & 0x3ff;
        tbl[h] = e === 0
            ? s * Math.pow(2, -14) * (f / 1024)
            : e === 31
                ? (f ? NaN : s * Infinity)
                : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return tbl;
})();

function f32ToF16Fallback(src: Float32Array): Uint16Array {
    const out = new Uint16Array(src.length);
    const f32 = new Float32Array(1);
    const u32 = new Uint32Array(f32.buffer);
    for (let i = 0; i < src.length; i++) {
        f32[0] = src[i];
        const x = u32[0];
        const sign = (x >>> 16) & 0x8000;
        const exp = (x >>> 23) & 0xff;
        const mant = x & 0x7fffff;
        if (exp === 0xff) {
            out[i] = sign | 0x7c00 | (mant ? 0x200 : 0);
            continue;
        }
        const e = exp - 112; // rebias 127 -> 15
        if (e >= 0x1f) {
            out[i] = sign | 0x7c00;
            continue;
        }
        if (e <= 0) {
            if (e < -10) {
                out[i] = sign;
                continue;
            }
            const m = mant | 0x800000;
            const shift = 14 - e;
            let half = m >>> shift;
            const rem = m & ((1 << shift) - 1);
            const halfway = 1 << (shift - 1);
            if (rem > halfway || (rem === halfway && (half & 1))) half++;
            out[i] = sign | half;
            continue;
        }
        let half = (e << 10) | (mant >>> 13);
        const rem = mant & 0x1fff;
        if (rem > 0x1000 || (rem === 0x1000 && (half & 1))) half++;
        out[i] = sign | half;
    }
    return out;
}

function f32ToF16Into(src: Float32Array, out: Uint16Array, outOffset: number = 0): void {
    if (hasFloat16Array) {
        const F16 = (globalThis as any).Float16Array;
        const f16 = new F16(out.buffer, out.byteOffset + (outOffset << 1), src.length);
        f16.set(src);
        return;
    }
    const f32 = new Float32Array(1);
    const u32 = new Uint32Array(f32.buffer);
    for (let i = 0; i < src.length; i++) {
        f32[0] = src[i];
        const x = u32[0];
        const sign = (x >>> 16) & 0x8000;
        const exp = (x >>> 23) & 0xff;
        const mant = x & 0x7fffff;
        if (exp === 0xff) {
            out[outOffset + i] = sign | 0x7c00 | (mant ? 0x200 : 0);
            continue;
        }
        const e = exp - 112;
        if (e >= 0x1f) {
            out[outOffset + i] = sign | 0x7c00;
            continue;
        }
        if (e <= 0) {
            if (e < -10) {
                out[outOffset + i] = sign;
                continue;
            }
            const m = mant | 0x800000;
            const shift = 14 - e;
            let half = m >>> shift;
            const rem = m & ((1 << shift) - 1);
            const halfway = 1 << (shift - 1);
            if (rem > halfway || (rem === halfway && (half & 1))) half++;
            out[outOffset + i] = sign | half;
            continue;
        }
        let half = (e << 10) | (mant >>> 13);
        const rem = mant & 0x1fff;
        if (rem > 0x1000 || (rem === 0x1000 && (half & 1))) half++;
        out[outOffset + i] = sign | half;
    }
}

function f32ToF16(src: Float32Array): Uint16Array {
    if (hasFloat16Array) {
        const F16 = (globalThis as any).Float16Array;
        return new Uint16Array(new F16(src).buffer);
    }
    return f32ToF16Fallback(src);
}

function f16ToF32(src: ArrayBufferView): Float32Array {
    if (hasFloat16Array) {
        const F16 = (globalThis as any).Float16Array;
        return new Float32Array(new F16(src.buffer, src.byteOffset, src.byteLength >>> 1));
    }
    const u16 = src instanceof Uint16Array
        ? src
        : new Uint16Array(src.buffer, src.byteOffset, src.byteLength >>> 1);
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) {
        out[i] = F16_TO_F32_TABLE[u16[i]];
    }
    return out;
}

/**
 * Zero-allocation argmax directly over float16 (via 65536-entry LUT) or float32 logits.
 * Eliminates a 607 KB Float32Array allocation on every generated token.
 */
function argmaxLogits(t: OrtType.Tensor): number {
    const dims = t.dims;
    const vocab = dims.length > 0 ? dims[dims.length - 1] : 0;
    const totalLen = (t.data as ArrayLike<number>).length;
    const start = (dims.length === 3 && dims[1] > 1) ? (dims[1] - 1) * vocab : 0;
    const end = vocab > 0 ? Math.min(totalLen, start + vocab) : totalLen;

    if (t.type === 'float16') {
        const raw = t.data as ArrayBufferView;
        const u16 = raw instanceof Uint16Array
            ? raw
            : new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength >>> 1);
        let best = 0;
        let bestVal = F16_TO_F32_TABLE[u16[start]];
        for (let i = start + 1; i < end; i++) {
            const v = F16_TO_F32_TABLE[u16[i]];
            if (v > bestVal) {
                bestVal = v;
                best = i - start;
            }
        }
        return best;
    }

    const a = t.data instanceof Float32Array ? t.data : Float32Array.from(t.data as ArrayLike<number>);
    let best = 0;
    let bestVal = a[start];
    for (let i = start + 1; i < end; i++) {
        if (a[i] > bestVal) {
            bestVal = a[i];
            best = i - start;
        }
    }
    return best;
}

// Check if an audio slice contains actual speech energy (prevents re-running LLM 3x during 1.35s VAD silence hangover!)
function hasSpeechEnergy(samples: Float32Array, threshold: number = 0.007): boolean {
    if (samples.length < 400) return false;
    const win = 800; // 50ms window at 16kHz
    for (let start = 0; start < samples.length; start += win) {
        const end = Math.min(samples.length, start + win);
        let sumSq = 0;
        for (let i = start; i < end; i++) {
            const v = samples[i];
            sumSq += v * v;
        }
        if (Math.sqrt(sumSq / (end - start)) >= threshold) {
            return true;
        }
    }
    return false;
}

// Trim trailing silence beyond 0.2s (3200 samples) so Encoder & Decoder never waste cycles on VAD hangover silence
function trimTrailingSilence(samples: Float32Array, threshold: number = 0.006): Float32Array {
    const win = 800; // 50ms
    let lastActiveEnd = samples.length;
    while (lastActiveEnd > 4800) {
        const start = Math.max(0, lastActiveEnd - win);
        let sumSq = 0;
        for (let i = start; i < lastActiveEnd; i++) {
            const v = samples[i];
            sumSq += v * v;
        }
        if (Math.sqrt(sumSq / (lastActiveEnd - start)) >= threshold) {
            break;
        }
        lastActiveEnd = start;
    }
    const paddedEnd = Math.min(samples.length, lastActiveEnd + 3200); // keep 0.2s trailing padding
    return paddedEnd < samples.length ? samples.subarray(0, paddedEnd) : samples;
}

// ─── Minimal Byte-Level BPE Decoder (Matching Sokuji) ───────────────────────────
interface TokenizerJsonLike {
    model: { vocab: Record<string, number> };
    added_tokens?: { id: number; content: string }[];
}

interface BpeDecoder {
    special: Map<number, string>;
    decode(ids: number[], opts?: { skipSpecial?: boolean }): string;
}

function charToByteTable(): Map<string, number> {
    const bs: number[] = [];
    for (let b = '!'.charCodeAt(0); b <= '~'.charCodeAt(0); b++) bs.push(b);
    for (let b = 0xa1; b <= 0xac; b++) bs.push(b);
    for (let b = 0xae; b <= 0xff; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
        if (!bs.includes(b)) {
            bs.push(b);
            cs.push(256 + n);
            n++;
        }
    }
    const table = new Map<string, number>();
    for (let i = 0; i < bs.length; i++) table.set(String.fromCharCode(cs[i]), bs[i]);
    return table;
}

function createBpeDecoder(tokenizerJson: TokenizerJsonLike): BpeDecoder {
    const idToToken: string[] = [];
    for (const [tok, id] of Object.entries(tokenizerJson.model.vocab)) idToToken[id] = tok;
    const special = new Map<number, string>();
    for (const t of tokenizerJson.added_tokens ?? []) special.set(t.id, t.content);
    const charToByte = charToByteTable();
    const utf8 = new TextDecoder('utf-8');

    return {
        special,
        decode(ids: number[], { skipSpecial = true } = {}) {
            const bytes: number[] = [];
            let out = '';
            const flush = () => {
                if (bytes.length) {
                    out += utf8.decode(new Uint8Array(bytes));
                    bytes.length = 0;
                }
            };

            for (const id of ids) {
                const sp = special.get(id);
                if (sp !== undefined) {
                    flush();
                    if (!skipSpecial) out += sp;
                    continue;
                }
                const tok = idToToken[id];
                if (tok === undefined) {
                    flush();
                    out += `<unk:${id}>`;
                    continue;
                }
                for (const ch of tok) {
                    const b = charToByte.get(ch);
                    if (b === undefined) {
                        flush();
                        out += ch;
                    } else {
                        bytes.push(b);
                    }
                }
            }
            flush();
            return out;
        }
    };
}

// ─── Whisper-style Log-Mel Spectrogram Front End ───────────────────────────────
export interface MelFilterbank {
    n_mels: number;
    n_freqs: number;
    data: number[][];
}

export interface LogMel {
    data: Float32Array;
    nMels: number;
    T: number;
    actualT: number;
}

const N_FFT = 400;
const HOP = 160;
const N_FREQS = N_FFT / 2 + 1; // 201
const N_FREQ_COUNT = 201;
const MEL_BUCKET_STEP = 100; // Align mel T to multiples of conv_window (100, 200, 300) for WebGPU shader cache hits

interface Fft400Tables {
    window: Float32Array;
    // Twiddle factors for 16x25 Cooley-Tukey: W_400^{k1 * n2}
    tw400Re: Float32Array;
    tw400Im: Float32Array;
    // Twiddle factors for 5x5 Cooley-Tukey: W_25^{a * b}
    tw25Re: Float32Array;
    tw25Im: Float32Array;
    // 5-point DFT constants
    c5_1: number; s5_1: number;
    c5_2: number; s5_2: number;
    // Scratch buffers (reused across frames, zero GC)
    gRe: Float32Array; // 16 * 25
    gIm: Float32Array; // 16 * 25
    tRe: Float32Array; // 25
    tIm: Float32Array; // 25
    fRe: Float32Array; // 16
    fIm: Float32Array; // 16
}

let fft400Cache: Fft400Tables | null = null;
let cachedFlatFilterbank: Float32Array | null = null;

function getFft400Tables(): Fft400Tables {
    if (fft400Cache) return fft400Cache;
    const window = new Float32Array(N_FFT);
    for (let n = 0; n < N_FFT; n++) {
        window[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT); // periodic Hann
    }
    const tw400Re = new Float32Array(16 * 25);
    const tw400Im = new Float32Array(16 * 25);
    for (let k1 = 0; k1 < 16; k1++) {
        for (let n2 = 0; n2 < 25; n2++) {
            const a = (-2 * Math.PI * k1 * n2) / 400;
            tw400Re[k1 * 25 + n2] = Math.cos(a);
            tw400Im[k1 * 25 + n2] = Math.sin(a);
        }
    }
    const tw25Re = new Float32Array(5 * 5);
    const tw25Im = new Float32Array(5 * 5);
    for (let a = 0; a < 5; a++) {
        for (let b = 0; b < 5; b++) {
            const ang = (-2 * Math.PI * a * b) / 25;
            tw25Re[a * 5 + b] = Math.cos(ang);
            tw25Im[a * 5 + b] = Math.sin(ang);
        }
    }
    fft400Cache = {
        window,
        tw400Re,
        tw400Im,
        tw25Re,
        tw25Im,
        c5_1: Math.cos((2 * Math.PI) / 5),
        s5_1: Math.sin((2 * Math.PI) / 5),
        c5_2: Math.cos((4 * Math.PI) / 5),
        s5_2: Math.sin((4 * Math.PI) / 5),
        gRe: new Float32Array(400),
        gIm: new Float32Array(400),
        tRe: new Float32Array(25),
        tIm: new Float32Array(25),
        fRe: new Float32Array(16),
        fIm: new Float32Array(16),
    };
    return fft400Cache;
}

// Bit-reversal indices for 16-point radix-2 FFT
const BITREV16 = new Uint8Array([0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15]);
const W16_RE = new Float32Array(8);
const W16_IM = new Float32Array(8);
for (let i = 0; i < 8; i++) {
    const a = (-2 * Math.PI * i) / 16;
    W16_RE[i] = Math.cos(a);
    W16_IM[i] = Math.sin(a);
}

/**
 * Exact 400-point Mixed-Radix Cooley-Tukey FFT (400 = 16 x (5 x 5)).
 * Computes power[0..200] with ~12.5x fewer ops than naive O(N^2) DFT.
 */
function fft400Power(frame: Float32Array, power: Float32Array, tbl: Fft400Tables): void {
    const { tw400Re, tw400Im, tw25Re, tw25Im, c5_1, s5_1, c5_2, s5_2, gRe, gIm, tRe, tIm, fRe, fIm } = tbl;

    // Step 1: 25 independent 16-point radix-2 FFTs along n1 (stride 25) + W_400 twiddle
    for (let n2 = 0; n2 < 25; n2++) {
        for (let i = 0; i < 16; i++) {
            fRe[i] = frame[BITREV16[i] * 25 + n2];
            fIm[i] = 0;
        }
        // Stage 1 (size 2)
        for (let i = 0; i < 16; i += 2) {
            const a = fRe[i], b = fRe[i + 1];
            fRe[i] = a + b;
            fRe[i + 1] = a - b;
        }
        // Stage 2 (size 4)
        for (let i = 0; i < 16; i += 4) {
            const r0 = fRe[i], r2 = fRe[i + 2];
            fRe[i] = r0 + r2; fRe[i + 2] = r0 - r2;
            const r1 = fRe[i + 1], r3 = fRe[i + 3];
            fRe[i + 1] = r1; fIm[i + 1] = -r3;
            fRe[i + 3] = r1; fIm[i + 3] = r3;
        }
        // Stage 3 (size 8)
        for (let i = 0; i < 16; i += 8) {
            for (let j = 0; j < 4; j++) {
                const wr = W16_RE[j << 1], wi = W16_IM[j << 1];
                const uRe = fRe[i + j], uIm = fIm[i + j];
                const vRe = fRe[i + j + 4], vIm = fIm[i + j + 4];
                const tr = vRe * wr - vIm * wi;
                const ti = vRe * wi + vIm * wr;
                fRe[i + j] = uRe + tr; fIm[i + j] = uIm + ti;
                fRe[i + j + 4] = uRe - tr; fIm[i + j + 4] = uIm - ti;
            }
        }
        // Stage 4 (size 16) + multiply W_400^{k1 * n2}
        for (let j = 0; j < 8; j++) {
            const wr = W16_RE[j], wi = W16_IM[j];
            const uRe = fRe[j], uIm = fIm[j];
            const vRe = fRe[j + 8], vIm = fIm[j + 8];
            const tr = vRe * wr - vIm * wi;
            const ti = vRe * wi + vIm * wr;

            const k1a = j;
            const ra = uRe + tr, ia = uIm + ti;
            const idxA = k1a * 25 + n2;
            const twrA = tw400Re[idxA], twiA = tw400Im[idxA];
            gRe[idxA] = ra * twrA - ia * twiA;
            gIm[idxA] = ra * twiA + ia * twrA;

            const k1b = j + 8;
            const rb = uRe - tr, ib = uIm - ti;
            const idxB = k1b * 25 + n2;
            const twrB = tw400Re[idxB], twiB = tw400Im[idxB];
            gRe[idxB] = rb * twrB - ib * twiB;
            gIm[idxB] = rb * twiB + ib * twrB;
        }
    }

    // Step 2: 16 independent 25-point FFTs (each as 5 x 5 Cooley-Tukey), writing power[k] for k <= 200
    for (let k1 = 0; k1 < 16; k1++) {
        const base = k1 * 25;
        // Sub-step 2a: 5 x 5-pt DFT along n2_a (stride 5) + W_25 twiddle
        for (let b = 0; b < 5; b++) {
            const r0 = gRe[base + b], i0 = gIm[base + b];
            const r1 = gRe[base + 5 + b], i1 = gIm[base + 5 + b];
            const r2 = gRe[base + 10 + b], i2 = gIm[base + 10 + b];
            const r3 = gRe[base + 15 + b], i3 = gIm[base + 15 + b];
            const r4 = gRe[base + 20 + b], i4 = gIm[base + 20 + b];

            const s14r = r1 + r4, d14r = r1 - r4;
            const s14i = i1 + i4, d14i = i1 - i4;
            const s23r = r2 + r3, d23r = r2 - r3;
            const s23i = i2 + i3, d23i = i2 - i3;

            // a = 0
            tRe[b] = r0 + s14r + s23r;
            tIm[b] = i0 + s14i + s23i;

            // a = 1, 4
            const m1r = r0 + c5_1 * s14r + c5_2 * s23r;
            const m1i = i0 + c5_1 * s14i + c5_2 * s23i;
            const p1r = s5_1 * d14i + s5_2 * d23i;
            const p1i = -(s5_1 * d14r + s5_2 * d23r);
            {
                const yr = m1r + p1r, yi = m1i + p1i;
                const twIdx = 5 + b;
                tRe[twIdx] = yr * tw25Re[twIdx] - yi * tw25Im[twIdx];
                tIm[twIdx] = yr * tw25Im[twIdx] + yi * tw25Re[twIdx];
            }
            {
                const yr = m1r - p1r, yi = m1i - p1i;
                const twIdx = 20 + b;
                tRe[twIdx] = yr * tw25Re[twIdx] - yi * tw25Im[twIdx];
                tIm[twIdx] = yr * tw25Im[twIdx] + yi * tw25Re[twIdx];
            }

            // a = 2, 3
            const m2r = r0 + c5_2 * s14r + c5_1 * s23r;
            const m2i = i0 + c5_2 * s14i + c5_1 * s23i;
            const p2r = s5_2 * d14i - s5_1 * d23i;
            const p2i = -(s5_2 * d14r - s5_1 * d23r);
            {
                const yr = m2r + p2r, yi = m2i + p2i;
                const twIdx = 10 + b;
                tRe[twIdx] = yr * tw25Re[twIdx] - yi * tw25Im[twIdx];
                tIm[twIdx] = yr * tw25Im[twIdx] + yi * tw25Re[twIdx];
            }
            {
                const yr = m2r - p2r, yi = m2i - p2i;
                const twIdx = 15 + b;
                tRe[twIdx] = yr * tw25Re[twIdx] - yi * tw25Im[twIdx];
                tIm[twIdx] = yr * tw25Im[twIdx] + yi * tw25Re[twIdx];
            }
        }

        // Sub-step 2b: 5 x 5-pt DFT along b (contiguous rows of 5) -> k2 = c*5 + a, k = k2*16 + k1
        for (let a = 0; a < 5; a++) {
            const row = a * 5;
            const r0 = tRe[row], i0 = tIm[row];
            const r1 = tRe[row + 1], i1 = tIm[row + 1];
            const r2 = tRe[row + 2], i2 = tIm[row + 2];
            const r3 = tRe[row + 3], i3 = tIm[row + 3];
            const r4 = tRe[row + 4], i4 = tIm[row + 4];

            const s14r = r1 + r4, d14r = r1 - r4;
            const s14i = i1 + i4, d14i = i1 - i4;
            const s23r = r2 + r3, d23r = r2 - r3;
            const s23i = i2 + i3, d23i = i2 - i3;

            // c = 0
            const k0 = a * 16 + k1;
            if (k0 < N_FREQ_COUNT) {
                const yr = r0 + s14r + s23r, yi = i0 + s14i + s23i;
                power[k0] = yr * yr + yi * yi;
            }
            // c = 1, 4
            const m1r = r0 + c5_1 * s14r + c5_2 * s23r;
            const m1i = i0 + c5_1 * s14i + c5_2 * s23i;
            const p1r = s5_1 * d14i + s5_2 * d23i;
            const p1i = -(s5_1 * d14r + s5_2 * d23r);
            const k1c = (5 + a) * 16 + k1;
            if (k1c < N_FREQ_COUNT) {
                const yr = m1r + p1r, yi = m1i + p1i;
                power[k1c] = yr * yr + yi * yi;
            }
            const k4c = (20 + a) * 16 + k1;
            if (k4c < N_FREQ_COUNT) {
                const yr = m1r - p1r, yi = m1i - p1i;
                power[k4c] = yr * yr + yi * yi;
            }
            // c = 2, 3
            const m2r = r0 + c5_2 * s14r + c5_1 * s23r;
            const m2i = i0 + c5_2 * s14i + c5_1 * s23i;
            const p2r = s5_2 * d14i - s5_1 * d23i;
            const p2i = -(s5_2 * d14r - s5_1 * d23r);
            const k2c = (10 + a) * 16 + k1;
            if (k2c < N_FREQ_COUNT) {
                const yr = m2r + p2r, yi = m2i + p2i;
                power[k2c] = yr * yr + yi * yi;
            }
            const k3c = (15 + a) * 16 + k1;
            if (k3c < N_FREQ_COUNT) {
                const yr = m2r - p2r, yi = m2i - p2i;
                power[k3c] = yr * yr + yi * yi;
            }
        }
    }
}

function getFlatFilterbank(filters: MelFilterbank): Float32Array {
    if (cachedFlatFilterbank) return cachedFlatFilterbank;
    const nMels = filters.n_mels;
    const fb = new Float32Array(nMels * N_FREQ_COUNT);
    for (let m = 0; m < nMels; m++) {
        for (let k = 0; k < N_FREQ_COUNT; k++) {
            fb[m * N_FREQ_COUNT + k] = filters.data[m][k];
        }
    }
    cachedFlatFilterbank = fb;
    return fb;
}

export function logMel(audio: Float32Array, filters: MelFilterbank, bucketAlign: boolean = true): LogMel {
    if (filters.n_freqs !== N_FREQS) {
        throw new Error(`mel filterbank has ${filters.n_freqs} bins, expected ${N_FREQS}`);
    }
    const tbl = getFft400Tables();
    const { window } = tbl;
    const nMels = filters.n_mels;
    const fb = getFlatFilterbank(filters);

    const pad = N_FFT / 2;
    const L = audio.length;
    const padded = new Float32Array(L + 2 * pad);
    for (let i = 0; i < pad; i++) padded[i] = audio[Math.min(L - 1, pad - i)] || 0;
    padded.set(audio, pad);
    for (let i = 0; i < pad; i++) padded[pad + L + i] = audio[Math.max(0, L - 2 - i)] || 0;

    const nFrames = 1 + Math.floor((padded.length - N_FFT) / HOP);
    const actualT = Math.max(1, nFrames - 1); // drop_last_frame = true
    // Align T to multiples of MEL_BUCKET_STEP (100, 200, 300) so WebGPU only compiles at most 3 shader shapes
    const T = bucketAlign
        ? Math.max(MEL_BUCKET_STEP, Math.ceil(actualT / MEL_BUCKET_STEP) * MEL_BUCKET_STEP)
        : actualT;

    const out = new Float32Array(nMels * T);
    const frame = new Float32Array(N_FFT);
    const power = new Float32Array(N_FREQ_COUNT);
    let gmax = -Infinity;

    for (let t = 0; t < actualT; t++) {
        const off = t * HOP;
        for (let n = 0; n < N_FFT; n++) frame[n] = padded[off + n] * window[n];
        fft400Power(frame, power, tbl);
        for (let m = 0; m < nMels; m++) {
            let sum = 0;
            const fbase = m * N_FREQ_COUNT;
            for (let k = 0; k < N_FREQ_COUNT; k++) sum += fb[fbase + k] * power[k];
            const v = Math.log10(Math.max(sum, 1e-10));
            out[m * T + t] = v;
            if (v > gmax) gmax = v;
        }
    }

    // Dynamic range clamp to (gmax - 8.0), scale (x + 4.0) / 4.0
    const minVal = gmax - 8.0;
    const silenceScaled = (minVal + 4.0) / 4.0;
    for (let m = 0; m < nMels; m++) {
        const rowBase = m * T;
        for (let t = 0; t < actualT; t++) {
            const v = out[rowBase + t];
            const clamped = v < minVal ? minVal : v;
            out[rowBase + t] = (clamped + 4.0) / 4.0;
        }
        // Fill padded tail frames with silence floor value
        for (let t = actualT; t < T; t++) {
            out[rowBase + t] = silenceScaled;
        }
    }

    return { data: out, nMels, T, actualT };
}

// ─── Prompt Configuration & Language Prefix Mapping ────────────────────────────
export interface Qwen3AsrPromptConfig {
    layout_version: number;
    mel?: { sample_rate: number; n_fft: number; hop_length: number; n_mels: number; filters_file: string; drop_last_frame: boolean };
    prompt: {
        prefix_ids: number[];
        suffix_ids: number[];
        audio_pad_id: number;
        asr_text_id: number;
        eos_ids: number[];
        max_new_tokens: number;
    };
    language_prefix_ids: Record<string, number[]>;
    audio_tokens: { conv_window: number; tokens_per_window: number };
    embedding: { file: string; dtype: 'int8' | 'float16' | 'float32'; shape: [number, number]; scales_file?: string };
    decoder: { num_layers: number; num_key_value_heads: number; head_dim: number; hidden_size: number; vocab_size: number };
    variants: Record<string, { encoder: string; decoder_init: string; decoder_step: string; weights: string; required_features: string[] }>;
}

const convOut = (t: number): number => Math.floor((t + 1) / 2);

export function audioTokenCount(melFrames: number, a: Qwen3AsrPromptConfig['audio_tokens']): number {
    const remainder = melFrames % a.conv_window;
    const tail = convOut(convOut(convOut(remainder)));
    return tail + Math.floor(melFrames / a.conv_window) * a.tokens_per_window;
}

export interface BuiltPrompt {
    ids: number[];
    audioStart: number;
    forced: boolean;
}

export function buildPromptIds(nAudio: number, cfg: Qwen3AsrPromptConfig, forceLang?: string): BuiltPrompt {
    const p = cfg.prompt;
    const ids = [...p.prefix_ids];
    const audioStart = ids.length;
    for (let i = 0; i < nAudio; i++) ids.push(p.audio_pad_id);
    ids.push(...p.suffix_ids);
    const forcedIds = forceLang ? cfg.language_prefix_ids[forceLang] : undefined;
    if (forcedIds) ids.push(...forcedIds);
    return { ids, audioStart, forced: Boolean(forcedIds) };
}

export interface SplitOutput {
    prefixIds: number[];
    textIds: number[];
    detectedPrefix: boolean;
}

export function splitGenerated(ids: number[], cfg: Qwen3AsrPromptConfig): SplitOutput {
    const eos = new Set(cfg.prompt.eos_ids);
    const body = ids.filter((id) => !eos.has(id));
    const cut = body.indexOf(cfg.prompt.asr_text_id);
    if (cut < 0) return { prefixIds: [], textIds: body, detectedPrefix: false };
    return { prefixIds: body.slice(0, cut), textIds: body.slice(cut + 1), detectedPrefix: true };
}

const LANG_ALIASES: Record<string, string> = {
    cantonese: 'yue',
    tl: 'fil',
    jap: 'ja',
    'zh-cn': 'zh',
    'zh-tw': 'zh',
    'zh-hk': 'yue',
    'zh-hans': 'zh',
    'zh-hant': 'zh',
    'en-us': 'en',
    'en-gb': 'en',
    'ja-jp': 'ja',
    'ko-kr': 'ko',
};

export function normalizeLangForPrefix(lang: string | undefined, cfg: Qwen3AsrPromptConfig): string | undefined {
    if (!lang || lang === 'auto' || lang === 'Auto Detect' || lang === 'autodetect') return undefined;
    const lower = lang.toLowerCase().trim();
    const primary = (LANG_ALIASES[lower] ?? lower).split(/[-_]/)[0];
    return primary in cfg.language_prefix_ids ? primary : undefined;
}

// ─── Qwen3-ASR Engine Class ────────────────────────────────────────────────────
class Qwen3AsrEngine {
    private variant: 'q4f16' | 'q4' = 'q4';
    private cfg: Qwen3AsrPromptConfig | null = null;
    private filters: MelFilterbank | null = null;
    private decoder: BpeDecoder | null = null;
    private eos: Set<number> = new Set();
    private hidden: number = 1024;

    private embI8: Int8Array | null = null;
    private embScales: Float32Array | null = null;
    private embF16: Uint16Array | null = null;
    private embF32: Float32Array | null = null;

    private encoderSession: OrtType.InferenceSession | null = null;
    private decoderInitSession: OrtType.InferenceSession | null = null;
    private decoderStepSession: OrtType.InferenceSession | null = null;
    private encoderMelType: string = 'float32';
    private usingGpuBufferKv: boolean = false;

    private isLoading = false;
    private isProcessing = false;
    private currentIsFinal = false;
    private currentAudioLength = 0;
    private abortCurrent = false;
    private processingQueue: Array<{ audio: Float32Array; asrLanguage: string; promptLanguage: string; isFinal: boolean }> = [];

    // Incremental segment streaming state (like Nemotron segment commit)
    private committedSampleOffset = 0;
    private committedText = '';
    private lastTranscribedLength = 0;
    private lastSegmentPartial = '';
    private lastFullPartial = '';

    private resetStreamState() {
        this.committedSampleOffset = 0;
        this.committedText = '';
        this.lastTranscribedLength = 0;
        this.lastSegmentPartial = '';
        this.lastFullPartial = '';
        this.currentAudioLength = 0;
    }

    async checkShaderF16Support(): Promise<boolean> {
        try {
            if (typeof navigator !== 'undefined' && (navigator as any).gpu) {
                const adapter = await (navigator as any).gpu.requestAdapter();
                if (adapter && adapter.features && adapter.features.has('shader-f16')) {
                    return true;
                }
            }
        } catch (e) {
            console.warn('[Qwen3 ASR] GPU adapter detection error:', e);
        }
        return false;
    }

    private embedRowInto(id: number, out: Float32Array, offset: number): void {
        const h = this.hidden;
        const o = id * h;
        if (this.embI8 && this.embScales) {
            const s = this.embScales[id] || 1.0;
            for (let i = 0; i < h; i++) out[offset + i] = this.embI8[o + i] * s;
        } else if (this.embF16) {
            out.set(f16ToF32(this.embF16.subarray(o, o + h)), offset);
        } else if (this.embF32) {
            out.set(this.embF32.subarray(o, o + h), offset);
        }
    }

    private async releaseSessions() {
        try { await (this.encoderSession as any)?.release?.(); } catch {}
        try { await (this.decoderInitSession as any)?.release?.(); } catch {}
        try { await (this.decoderStepSession as any)?.release?.(); } catch {}
        this.encoderSession = null;
        this.decoderInitSession = null;
        this.decoderStepSession = null;
    }

    async load() {
        if (this.isLoading) return;
        if (this.encoderSession && this.decoderInitSession && this.decoderStepSession) {
            post({ type: 'loaded', payload: true });
            return;
        }

        this.isLoading = true;
        try {
            post({ type: 'log', payload: 'Checking WebGPU capabilities for Qwen3-ASR...' });
            const hasShaderF16 = await this.checkShaderF16Support();
            this.variant = hasShaderF16 ? 'q4f16' : 'q4';
            post({
                type: 'log',
                payload: `Selected variant: ${this.variant} (shader-f16 supported: ${hasShaderF16})`
            });

            const encoderFileName = this.variant === 'q4f16' ? 'encoder.fp16.onnx' : 'encoder.onnx';
            const decoderInitFileName = this.variant === 'q4f16' ? 'decoder_init.q4f16.onnx' : 'decoder_init.int4.onnx';
            const decoderStepFileName = this.variant === 'q4f16' ? 'decoder_step.q4f16.onnx' : 'decoder_step.int4.onnx';
            const weightsFileName = this.variant === 'q4f16' ? 'decoder_weights.q4f16.data' : 'decoder_weights.int4.data';

            const requiredFiles = [
                'prompt_config.json',
                'mel_filters.json',
                'tokenizer.json',
                'tokenizer_config.json',
                'embed_scales.f32.bin',
                'embed_tokens.int8.bin',
                encoderFileName,
                decoderInitFileName,
                decoderStepFileName,
                weightsFileName,
            ];

            const totalBytesAll = requiredFiles.reduce((acc, f) => acc + (FILE_SIZES[f] || 1000000), 0);
            let downloadedOverall = 0;
            const cache = await caches.open(CACHE_NAME);

            // Step 1: Ensure all required files are cached in Cache Storage first WITHOUT keeping all 888MB in JS RAM at once!
            for (const file of requiredFiles) {
                const url = `${HF_BASE_URL}${file}`;
                const matched = await cache.match(url);

                if (matched) {
                    downloadedOverall += FILE_SIZES[file] || 1000000;
                    const percent = Math.min(90, (downloadedOverall / totalBytesAll) * 100);
                    post({
                        type: 'progress',
                        payload: { status: 'progress', file: `Verified ${file} in cache`, progress: percent }
                    });
                } else {
                    post({ type: 'log', payload: `[Qwen3 ASR] Downloading ${file}...` });
                    const response = await fetch(url);
                    if (!response.ok) {
                        throw new Error(`Failed to download ${file}: HTTP ${response.status}`);
                    }

                    const contentLength = Number(response.headers.get('content-length')) || FILE_SIZES[file] || 0;
                    const reader = response.body?.getReader();

                    if (!reader) {
                        const buf = await response.arrayBuffer();
                        await cache.put(url, new Response(buf));
                        downloadedOverall += contentLength;
                    } else {
                        const chunks: Uint8Array[] = [];
                        let fileDownloaded = 0;

                        while (true) {
                            const { done, value } = await reader.read();
                            if (done) break;
                            if (value) {
                                chunks.push(value);
                                fileDownloaded += value.length;
                                const filePercent = contentLength > 0 ? (fileDownloaded / contentLength) * 100 : 50;
                                const totalPercent = Math.min(90, ((downloadedOverall + fileDownloaded) / totalBytesAll) * 100);
                                post({
                                    type: 'progress',
                                    payload: {
                                        status: 'progress',
                                        file: `Downloading ${file} (${Math.round(filePercent)}%)`,
                                        progress: totalPercent
                                    }
                                });
                            }
                        }

                        const totalBuf = new Uint8Array(fileDownloaded);
                        let offset = 0;
                        for (const chunk of chunks) {
                            totalBuf.set(chunk, offset);
                            offset += chunk.length;
                        }
                        await cache.put(url, new Response(totalBuf.buffer));
                        downloadedOverall += fileDownloaded;
                    }
                }
            }

            const readCachedBuffer = async (file: string): Promise<ArrayBuffer> => {
                const hit = await cache.match(`${HF_BASE_URL}${file}`);
                if (!hit) throw new Error(`Cached file ${file} missing.`);
                return await hit.arrayBuffer();
            };

            post({ type: 'progress', payload: { status: 'progress', file: 'Parsing configs and tokenizer...', progress: 92 } });

            const textDecoder = new TextDecoder();
            this.cfg = JSON.parse(textDecoder.decode(await readCachedBuffer('prompt_config.json'))) as Qwen3AsrPromptConfig;
            this.filters = JSON.parse(textDecoder.decode(await readCachedBuffer('mel_filters.json'))) as MelFilterbank;
            getFlatFilterbank(this.filters);

            // Parse tokenizer and immediately allow the raw 11MB buffer + JSON AST to be garbage-collected
            {
                const tokBuf = await readCachedBuffer('tokenizer.json');
                this.decoder = createBpeDecoder(JSON.parse(textDecoder.decode(tokBuf)));
            }

            this.eos = new Set(this.cfg.prompt.eos_ids);
            this.hidden = this.cfg.decoder?.hidden_size || 1024;

            // Load Embedding table
            const emb = this.cfg.embedding;
            const embBuf = await readCachedBuffer(emb.file);
            this.embI8 = emb.dtype === 'int8' ? new Int8Array(embBuf) : null;
            this.embScales = emb.dtype === 'int8' && emb.scales_file
                ? new Float32Array(await readCachedBuffer(emb.scales_file))
                : null;
            this.embF16 = emb.dtype === 'float16' ? new Uint16Array(embBuf) : null;
            this.embF32 = emb.dtype === 'float32' ? new Float32Array(embBuf) : null;

            // Setup ONNX Runtime Web
            ort = await getOrt();
            configureOrtEnv(ort);

            post({ type: 'progress', payload: { status: 'progress', file: 'Creating WebGPU Inference Sessions...', progress: 95 } });

            // Match Sokuji: pure ['webgpu'] execution provider so nodes are never split across WebGPU and WASM
            const gpuOpts = (extra: Record<string, unknown> = {}) => ({
                executionProviders: ['webgpu'],
                graphOptimizationLevel: 'all' as const,
                ...extra,
            });

            const kvGpuLocations = {
                present_keys: 'gpu-buffer' as const,
                present_values: 'gpu-buffer' as const,
                logits: 'cpu' as const,
            };

            try {
                {
                    let encBuf: ArrayBuffer | null = await readCachedBuffer(encoderFileName);
                    this.encoderSession = await ort.InferenceSession.create(encBuf, gpuOpts());
                    encBuf = null;
                }
                await new Promise(r => setTimeout(r, 20));

                {
                    const decInitBuf = await readCachedBuffer(decoderInitFileName);
                    const decStepBuf = await readCachedBuffer(decoderStepFileName);
                    let weightsBytes: Uint8Array | null = new Uint8Array(await readCachedBuffer(weightsFileName));

                    try {
                        this.decoderInitSession = await ort.InferenceSession.create(
                            decInitBuf,
                            gpuOpts({
                                externalData: [{ path: weightsFileName, data: weightsBytes }],
                                preferredOutputLocation: kvGpuLocations,
                            })
                        );
                        this.decoderStepSession = await ort.InferenceSession.create(
                            decStepBuf,
                            gpuOpts({
                                externalData: [{ path: weightsFileName, data: weightsBytes }],
                                preferredOutputLocation: kvGpuLocations,
                            })
                        );
                        this.usingGpuBufferKv = true;
                    } catch (kvErr) {
                        console.warn('[Qwen3 ASR] GPU-buffer KV cache unavailable, retrying standard WebGPU:', kvErr);
                        try { await (this.decoderInitSession as any)?.release?.(); } catch {}
                        try { await (this.decoderStepSession as any)?.release?.(); } catch {}
                        this.decoderInitSession = await ort.InferenceSession.create(
                            decInitBuf,
                            gpuOpts({ externalData: [{ path: weightsFileName, data: weightsBytes }] })
                        );
                        this.decoderStepSession = await ort.InferenceSession.create(
                            decStepBuf,
                            gpuOpts({ externalData: [{ path: weightsFileName, data: weightsBytes }] })
                        );
                        this.usingGpuBufferKv = false;
                    }
                    weightsBytes = null;
                }

                this.encoderMelType = (this.encoderSession as any).inputMetadata?.[0]?.type ?? 'float32';
                post({ type: 'log', payload: `WebGPU sessions created successfully (GPU KV-cache: ${this.usingGpuBufferKv}).` });
            } catch (webgpuErr: any) {
                console.warn('[Qwen3 ASR] WebGPU session creation failed, falling back to WASM:', webgpuErr);
                await this.releaseSessions();

                const wasmOpts = (extra: Record<string, unknown> = {}) => ({
                    executionProviders: ['wasm'],
                    graphOptimizationLevel: 'all' as const,
                    enableCpuMemArena: true,
                    ...extra,
                });
                {
                    const encBuf = await readCachedBuffer(encoderFileName);
                    this.encoderSession = await ort.InferenceSession.create(encBuf, wasmOpts());
                }
                {
                    const decInitBuf = await readCachedBuffer(decoderInitFileName);
                    const decStepBuf = await readCachedBuffer(decoderStepFileName);
                    const weightsBytes = new Uint8Array(await readCachedBuffer(weightsFileName));
                    this.decoderInitSession = await ort.InferenceSession.create(
                        decInitBuf,
                        wasmOpts({ externalData: [{ path: weightsFileName, data: weightsBytes }] })
                    );
                    this.decoderStepSession = await ort.InferenceSession.create(
                        decStepBuf,
                        wasmOpts({ externalData: [{ path: weightsFileName, data: weightsBytes }] })
                    );
                }
                this.usingGpuBufferKv = false;
                this.encoderMelType = (this.encoderSession as any).inputMetadata?.[0]?.type ?? 'float32';
            }

            await new Promise(r => setTimeout(r, 20));

            // Step 3: Fast WebGPU Shader Warmup (1 step: encoder + decoder_init + 1 decoder_step)
            const isMobile = typeof navigator !== 'undefined' && /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            if (!isMobile) {
                post({ type: 'progress', payload: { status: 'progress', file: 'Compiling WebGPU shaders...', progress: 98 } });
                post({ type: 'log', payload: 'Warming up WebGPU shaders...' });
                try {
                    await this.runSingleSegmentInference(new Float32Array(1600), 'zh', 'zh-TW', true);
                } catch (warmupErr) {
                    console.warn('[Qwen3 ASR] Warmup skipped:', warmupErr);
                }
            }

            post({ type: 'loaded', payload: true });
            post({ type: 'log', payload: 'Qwen3-ASR model loaded and ready!' });
        } catch (err: any) {
            console.error('[Qwen3 ASR Load Error]:', err);
            post({ type: 'error', payload: `Error loading Qwen3-ASR: ${err?.message || err}` });
            await this.releaseSessions();
        } finally {
            this.isLoading = false;
        }
    }

    async transcribe(audio: Float32Array, asrLanguage: string, promptLanguage: string, isFinal: boolean = true) {
        if (!this.encoderSession || !this.decoderInitSession || !this.decoderStepSession || !this.filters || !this.cfg || !this.decoder) {
            post({ type: 'error', payload: 'Qwen3 ASR engine is not loaded.' });
            return;
        }

        // If an interim pass is currently running and isFinal arrives:
        // Check if the user actually spoke new words after this.currentAudioLength.
        // - If YES (more speech was spoken after the in-flight interim chunk): abort the outdated interim chunk immediately!
        // - If NO (the trailing audio since this.currentAudioLength is just VAD hangover silence): let the in-flight chunk finish
        //   streaming its tokens, and then processQueue() will finalize it in 0ms without re-running the GPU!
        if (this.isProcessing && !this.currentIsFinal && isFinal) {
            const trailingSlice = audio.length > this.currentAudioLength
                ? audio.subarray(this.currentAudioLength)
                : new Float32Array(0);
            if (trailingSlice.length >= 3200 && hasSpeechEnergy(trailingSlice)) {
                this.abortCurrent = true;
            }
        }

        // Keep only final requests in queue; latest interim audio supersedes older queued interim items
        this.processingQueue = this.processingQueue.filter(req => req.isFinal);
        this.processingQueue.push({ audio, asrLanguage, promptLanguage, isFinal });
        this.processQueue();
    }

    private async processQueue() {
        if (this.isProcessing || this.processingQueue.length === 0) {
            return;
        }

        this.isProcessing = true;
        this.abortCurrent = false;
        const { audio, asrLanguage, promptLanguage, isFinal } = this.processingQueue.shift()!;
        this.currentIsFinal = isFinal;
        this.currentAudioLength = audio.length;

        try {
            // Detect if a brand-new recording session started
            if (audio.length < this.lastTranscribedLength) {
                this.resetStreamState();
                this.currentAudioLength = audio.length;
            }

            const isMobile = typeof navigator !== 'undefined' && /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
            const newAudioSlice = audio.subarray(this.lastTranscribedLength);
            const hasNewSpeech = hasSpeechEnergy(newAudioSlice);
            // Desktop: 0.4s (6400 samples) for ultra-responsive streaming; Mobile: 1.0s (16000 samples) to avoid saturating mobile GPU
            const minNewInterimSamples = isMobile ? 16000 : 6400;

            if (!isFinal) {
                if (audio.length < 8000 || (this.lastFullPartial && (newAudioSlice.length < minNewInterimSamples || !hasNewSpeech))) {
                    post({ type: 'transcription-partial', payload: this.lastFullPartial });
                    return;
                }
            }

            // If we are on isFinal and no new speech energy arrived since the last interim transcription
            // (because the last 1.15s~1.35s before VAD speech-end is silence!), finalize in 0ms without re-running the LLM!
            if (isFinal && this.lastFullPartial && (newAudioSlice.length < 3200 || !hasNewSpeech)) {
                const finalOut = this.lastFullPartial;
                this.resetStreamState();
                post({ type: 'transcription', payload: { text: finalOut, isFinal: true } });
                return;
            }

            // Commit completed 2.8-second segments (44,800 samples) so normal utterances run in a single pass
            const SEGMENT_COMMIT_SAMPLES = 44800; // 2.8s
            let activeSlice = audio.subarray(this.committedSampleOffset);

            while (activeSlice.length > MAX_SEGMENT_SAMPLES && !this.abortCurrent) {
                const chunk = activeSlice.subarray(0, SEGMENT_COMMIT_SAMPLES);
                const chunkText = await this.runSingleSegmentInference(
                    chunk,
                    asrLanguage,
                    promptLanguage,
                    false,
                    false,
                    this.committedText
                );
                this.committedSampleOffset += SEGMENT_COMMIT_SAMPLES - 2400; // 0.15s overlap
                if (chunkText.trim()) {
                    this.committedText = (this.committedText + chunkText).trim();
                    this.lastFullPartial = this.committedText;
                    post({ type: 'transcription-partial', payload: { text: this.committedText, stillBusy: true } });
                }
                activeSlice = audio.subarray(this.committedSampleOffset);
            }

            const trimmedActiveSlice = trimTrailingSilence(activeSlice);
            const segmentText = await this.runSingleSegmentInference(
                trimmedActiveSlice,
                asrLanguage,
                promptLanguage,
                false,
                isFinal,
                this.committedText
            );

            this.lastTranscribedLength = audio.length;
            this.lastSegmentPartial = segmentText;
            const combinedText = (this.committedText + segmentText).trim();
            this.lastFullPartial = combinedText;

            if (isFinal) {
                this.resetStreamState();
                post({ type: 'transcription', payload: { text: combinedText, isFinal: true } });
            } else {
                if (activeSlice.length >= SEGMENT_COMMIT_SAMPLES && segmentText.trim().length > 0) {
                    this.committedSampleOffset = audio.length - 2400; // keep 0.15s overlap
                    this.committedText = combinedText;
                    this.lastSegmentPartial = '';
                }
                // Release isAsrBusy in App.tsx now that the interim chunk is completely done
                post({ type: 'transcription-partial', payload: combinedText });
            }
        } catch (err: any) {
            if (err?.message === 'ABORTED') {
                // Ensure App.tsx busy state is cleared if aborted
                post({ type: 'transcription-partial', payload: this.lastFullPartial });
            } else {
                console.error('[Qwen3 ASR Transcribe Error]:', err);
                post({ type: 'error', payload: `Transcription error: ${err?.message || err}` });
            }
        } finally {
            this.isProcessing = false;
            this.abortCurrent = false;
            this.processQueue();
        }
    }

    cancel() {
        this.processingQueue = [];
        if (this.isProcessing) {
            this.abortCurrent = true;
        }
        this.resetStreamState();
        post({ type: 'transcription-partial', payload: '' });
    }

    private async runSingleSegmentInference(
        audio: Float32Array,
        asrLanguage?: string,
        promptLanguage?: string,
        isWarmup: boolean = false,
        isFinal: boolean = true,
        prefixText: string = ''
    ): Promise<string> {
        if (audio.length < 320) {
            return '';
        }

        const shouldConvertToTraditional = isTraditionalChinese(promptLanguage) || isTraditionalChinese(asrLanguage);

        if (!ort) ort = await getOrt();

        let melTensor: OrtType.Tensor | null = null;
        let af: OrtType.Tensor | null = null;
        let initEmbedsTensor: OrtType.Tensor | null = null;
        let initPosTensor: OrtType.Tensor | null = null;
        let initLogitsTensor: OrtType.Tensor | null = null;
        let pastK: OrtType.Tensor | null = null;
        let pastV: OrtType.Tensor | null = null;

        const t0 = performance.now();

        try {
            // 1. Extract Whisper-style log-mel spectrogram (400-pt Mixed-Radix FFT + 100-frame bucket alignment)
            const mel = logMel(audio, this.filters!, true);
            const melData = this.encoderMelType === 'float16' ? f32ToF16(mel.data) : mel.data;
            const tMel = performance.now();

            // 2. Run Encoder
            melTensor = new ort.Tensor(this.encoderMelType as any, melData as any, [1, mel.nMels, mel.T]);
            const encResults = await this.encoderSession!.run({ mel: melTensor });
            melTensor.dispose();
            melTensor = null;

            af = encResults.audio_features as OrtType.Tensor;
            const nAudio = af.dims[1];
            const tEnc = performance.now();

            if (this.abortCurrent && !isWarmup) {
                throw new Error('ABORTED');
            }

            // 3. Construct prompt tokens sequence
            const targetLang = normalizeLangForPrefix(promptLanguage || asrLanguage, this.cfg!) || 'zh';
            const { ids, audioStart } = buildPromptIds(nAudio, this.cfg!, targetLang);

            // 4. Decode Deps & Input Types
            const initInputMeta = (this.decoderInitSession as any).inputMetadata;
            const stepInputMeta = (this.decoderStepSession as any).inputMetadata;
            const embType = initInputMeta?.[0]?.type ?? 'float32';
            const stepEmbType = stepInputMeta?.[0]?.type ?? embType;

            // 5. Build prompt embeddings directly in target precision (avoids FP16->FP32->FP16 double conversion)
            const promptLen = ids.length;
            const h = this.hidden;
            const tmpRow = new Float32Array(h);

            if (embType === 'float16') {
                const promptEmbedsF16 = new Uint16Array(promptLen * h);
                for (let i = 0; i < promptLen; i++) {
                    if (i >= audioStart && i < audioStart + nAudio) continue;
                    this.embedRowInto(ids[i], tmpRow, 0);
                    f32ToF16Into(tmpRow, promptEmbedsF16, i * h);
                }
                if (af.type === 'float16') {
                    const rawAf = af.data as ArrayBufferView;
                    const afU16 = rawAf instanceof Uint16Array
                        ? rawAf
                        : new Uint16Array(rawAf.buffer, rawAf.byteOffset, rawAf.byteLength >>> 1);
                    promptEmbedsF16.set(afU16.subarray(0, nAudio * h), audioStart * h);
                } else {
                    const afF16 = f32ToF16((af.data as Float32Array).subarray(0, nAudio * h));
                    promptEmbedsF16.set(afF16, audioStart * h);
                }
                initEmbedsTensor = new ort.Tensor('float16' as any, promptEmbedsF16 as any, [1, promptLen, h]);
            } else {
                const promptEmbeds = new Float32Array(promptLen * h);
                for (let i = 0; i < promptLen; i++) {
                    if (i >= audioStart && i < audioStart + nAudio) continue;
                    this.embedRowInto(ids[i], promptEmbeds, i * h);
                }
                const afF32 = af.type === 'float16' ? f16ToF32(af.data as ArrayBufferView) : (af.data as Float32Array);
                promptEmbeds.set(afF32.subarray(0, nAudio * h), audioStart * h);
                initEmbedsTensor = new ort.Tensor('float32', promptEmbeds, [1, promptLen, h]);
            }
            af.dispose();
            af = null;

            const initPosBig = new BigInt64Array(promptLen);
            for (let i = 0; i < promptLen; i++) initPosBig[i] = BigInt(i);
            initPosTensor = new ort.Tensor('int64', initPosBig, [1, promptLen]);

            // 6. Prefill step: decoder_init
            const initOut = await this.decoderInitSession!.run({
                input_embeds: initEmbedsTensor,
                position_ids: initPosTensor,
            });
            initEmbedsTensor.dispose();
            initEmbedsTensor = null;
            initPosTensor.dispose();
            initPosTensor = null;

            pastK = initOut.present_keys as OrtType.Tensor;
            pastV = initOut.present_values as OrtType.Tensor;
            initLogitsTensor = initOut.logits as OrtType.Tensor;
            const tPrefill = performance.now();

            if (this.abortCurrent && !isWarmup) {
                throw new Error('ABORTED');
            }

            let nextToken = argmaxLogits(initLogitsTensor);
            initLogitsTensor.dispose();
            initLogitsTensor = null;

            const generatedIds = [nextToken];

            let pos = promptLen;
            const actualAudioTokens = audioTokenCount(mel.actualT, this.cfg!.audio_tokens);
            const audioBoundedMax = Math.min(48, Math.max(8, Math.ceil(actualAudioTokens * 0.85) + 5));
            const maxTokens = isWarmup ? 2 : (isFinal ? audioBoundedMax : Math.min(24, audioBoundedMax));
            let lastEmittedCombined = this.lastFullPartial;
            let lastPartialEmitTime = 0;

            if (!isWarmup && !this.eos.has(nextToken)) {
                const { textIds } = splitGenerated(generatedIds, this.cfg!);
                if (textIds.length > 0) {
                    const firstPartial = this.decoder!.decode(textIds).trim();
                    if (firstPartial) {
                        const formatted = shouldConvertToTraditional ? toTraditionalChinese(firstPartial) : firstPartial;
                        const combined = prefixText + formatted;
                        if (combined.length >= lastEmittedCombined.length && combined !== lastEmittedCombined) {
                            lastEmittedCombined = combined;
                            lastPartialEmitTime = performance.now();
                            post({ type: 'transcription-partial', payload: { text: combined, stillBusy: true } });
                        }
                    }
                }
            }

            // 7. Autoregressive Greedy Generation Loop (GPU-resident KV cache + zero-alloc step buffers)
            const stepRow = tmpRow;
            const stepRowF16 = stepEmbType === 'float16' ? new Uint16Array(h) : null;
            const posBigArray = new BigInt64Array(1);

            while ((isWarmup || !this.eos.has(nextToken)) && generatedIds.length < maxTokens) {
                if (this.abortCurrent && !isWarmup) {
                    throw new Error('ABORTED');
                }
                const tokenToEmbed = isWarmup && this.eos.has(nextToken) ? 100 : nextToken;
                this.embedRowInto(tokenToEmbed, stepRow, 0);
                posBigArray[0] = BigInt(pos);

                let stepEmbedsTensor: OrtType.Tensor;
                if (stepRowF16) {
                    f32ToF16Into(stepRow, stepRowF16, 0);
                    stepEmbedsTensor = new ort.Tensor('float16' as any, stepRowF16 as any, [1, 1, h]);
                } else {
                    stepEmbedsTensor = new ort.Tensor('float32', stepRow, [1, 1, h]);
                }
                const stepPosTensor = new ort.Tensor('int64', posBigArray, [1, 1]);

                const prevK = pastK!;
                const prevV = pastV!;
                const stepOut = await this.decoderStepSession!.run({
                    input_embeds: stepEmbedsTensor,
                    position_ids: stepPosTensor,
                    past_keys: prevK,
                    past_values: prevV,
                });

                // Immediately dispose consumed inputs & previous KV-cache GPUBuffers
                stepEmbedsTensor.dispose();
                stepPosTensor.dispose();
                prevK.dispose();
                prevV.dispose();

                pastK = stepOut.present_keys as OrtType.Tensor;
                pastV = stepOut.present_values as OrtType.Tensor;
                const stepLogitsTensor = stepOut.logits as OrtType.Tensor;
                nextToken = argmaxLogits(stepLogitsTensor);
                stepLogitsTensor.dispose();

                generatedIds.push(nextToken);
                pos++;

                // Stop immediately if the model repeats the same token 3 times or 2-token pattern
                const len = generatedIds.length;
                if (!isWarmup && len >= 5) {
                    if (
                        (generatedIds[len - 1] === generatedIds[len - 2] &&
                         generatedIds[len - 2] === generatedIds[len - 3]) ||
                        (len >= 6 &&
                         generatedIds[len - 1] === generatedIds[len - 3] &&
                         generatedIds[len - 2] === generatedIds[len - 4])
                    ) {
                        break;
                    }
                }

                // Throttle partial BPE decode & postMessage (every 2 tokens or 40ms) to minimize JS overhead
                const now = performance.now();
                if (!isWarmup && !this.eos.has(nextToken) && (len % 2 === 0 || now - lastPartialEmitTime >= 40)) {
                    const { textIds } = splitGenerated(generatedIds, this.cfg!);
                    if (textIds.length > 0) {
                        const partialText = this.decoder!.decode(textIds).trim();
                        if (partialText) {
                            const formattedPartial = shouldConvertToTraditional ? toTraditionalChinese(partialText) : partialText;
                            const combined = prefixText + formattedPartial;
                            if (combined.length >= lastEmittedCombined.length && combined !== lastEmittedCombined) {
                                lastEmittedCombined = combined;
                                lastPartialEmitTime = now;
                                post({ type: 'transcription-partial', payload: { text: combined, stillBusy: true } });
                            }
                        }
                    }
                }
            }

            /*const tEnd = performance.now();
            if (!isWarmup) {
                const decMs = tEnd - tPrefill;
                const decTokens = Math.max(1, generatedIds.length - 1);
                const tokPerSec = decMs > 0 ? (decTokens / (decMs / 1000)).toFixed(1) : '0.0';
				console.log(`[Qwen3 Perf] mel=${(tMel - t0).toFixed(1)}ms enc=${(tEnc - tMel).toFixed(1)}ms(T=${mel.actualT}->${mel.T}) prefill=${(tPrefill - tEnc).toFixed(1)}ms dec=${decMs.toFixed(1)}ms (${generatedIds.length} tok, ${tokPerSec} tok/s, kvGpu=${this.usingGpuBufferKv})`);
                post({
                    type: 'log',
                    payload: `[Qwen3 Perf] mel=${(tMel - t0).toFixed(1)}ms enc=${(tEnc - tMel).toFixed(1)}ms(T=${mel.actualT}->${mel.T}) prefill=${(tPrefill - tEnc).toFixed(1)}ms dec=${decMs.toFixed(1)}ms (${generatedIds.length} tok, ${tokPerSec} tok/s, kvGpu=${this.usingGpuBufferKv})`
                });
            }*/

            if (isWarmup) return '';

            // 8. Split generated tokens (cuts at <asr_text> and removes EOS)
            const { textIds } = splitGenerated(generatedIds, this.cfg!);
            const finalText = this.decoder!.decode(textIds).trim();
            return shouldConvertToTraditional ? toTraditionalChinese(finalText) : finalText;
        } finally {
            try { pastK?.dispose(); } catch {}
            try { pastV?.dispose(); } catch {}
            try { melTensor?.dispose(); } catch {}
            try { af?.dispose(); } catch {}
            try { initEmbedsTensor?.dispose(); } catch {}
            try { initPosTensor?.dispose(); } catch {}
            try { initLogitsTensor?.dispose(); } catch {}
        }
    }

    async unload() {
        await this.releaseSessions();
        this.decoder = null;
        this.filters = null;
        this.cfg = null;
        this.embI8 = null;
        this.embScales = null;
        this.embF16 = null;
        this.embF32 = null;
        post({ type: 'unloaded', payload: true });
    }
}

const engine = new Qwen3AsrEngine();

self.onmessage = async (e: MessageEvent<WorkerMessage>) => {
    const { type, payload } = e.data;
    switch (type) {
        case 'load':
            await engine.load();
            break;
        case 'transcribe':
            await engine.transcribe(payload.audio, payload.asrLanguage, payload.promptLanguage, payload.isFinal);
            break;
        case 'unload':
            await engine.unload();
            break;
        case 'cancel':
            engine.cancel();
            break;
        default:
            break;
    }
};
