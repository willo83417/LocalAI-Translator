// Polyfill SharedArrayBuffer if not defined in worker scope
if (typeof (globalThis as any).SharedArrayBuffer === 'undefined') {
    (globalThis as any).SharedArrayBuffer = ArrayBuffer;
}

import type * as OrtType from 'onnxruntime-web/webgpu';
import { toTraditionalChinese, isTraditionalChinese } from '../utils/chineseConverter';
import { getOrt, configureOrtEnv } from '../utils/wasmSupport';

let ort: typeof OrtType;

interface WorkerMessage {
    type: 'load' | 'transcribe' | 'unload' | 'cancel';
    payload?: any;
}

interface AppMessage {
    type: 'log' | 'transcription' | 'transcription-partial' | 'loaded' | 'error' | 'progress' | 'unloaded';
    payload: any;
}

const post = (message: AppMessage) => self.postMessage(message);

// ─── Exact Model Specifications (jeffpeng3/nemotron-3.5-asr-streaming-0.6b-onnx-int4-dynamic) ───
const C = {
    BASE: 'https://huggingface.co/jeffpeng3/nemotron-3.5-asr-streaming-0.6b-onnx-int4-dynamic/resolve/main/',
    CACHE_NAME: 'nemotron-asr-int4-1',
    SR: 16000,
    N_FFT: 512,
    HOP: 160,
    WIN: 400,
    N_MELS: 128,
    FMIN: 0,
    FMAX: 8000,
    PREEMPH: 0.97,
    LOG_GUARD: 1e-10,
    CACHE_FRAMES: 9,
    LAYERS: 24,
    D_MODEL: 1024,
    DEC_HID: 640,
    DEC_LAYERS: 2,
    VOCAB: 13088,
    BLANK: 13087,
    MAX_SYM: 10,
    BLANK_PENALTY: 0.5,
    BLANK_TOP2_THRESHOLD: 0.3,
} as const;

type ProfileName = 'TURBO' | 'FAST' | 'BALANCED' | 'NORMAL' | 'HIGH';

const PROFILES: Record<ProfileName, { encoder: string; encoderData: string; latencyMs: number; newFrames: number }> = {
    TURBO:    { encoder: 'encoder.onnx', encoderData: 'encoder.onnx.data', latencyMs: 80,   newFrames: 8   },
    FAST:     { encoder: 'encoder.onnx', encoderData: 'encoder.onnx.data', latencyMs: 160,  newFrames: 16  },
    BALANCED: { encoder: 'encoder.onnx', encoderData: 'encoder.onnx.data', latencyMs: 320,  newFrames: 32  },
    NORMAL:   { encoder: 'encoder.onnx', encoderData: 'encoder.onnx.data', latencyMs: 560,  newFrames: 56  },
    HIGH:     { encoder: 'encoder.onnx', encoderData: 'encoder.onnx.data', latencyMs: 1120, newFrames: 112 },
};

// ─── Sparse Slaney Mel Filterbank & Radix-2 512-pt FFT (~15x faster than dense 128x257 loop) ───
interface SparseMelFB {
    start: Int32Array;
    end: Int32Array;
    offset: Int32Array;
    weights: Float32Array;
}

function hzToMel(hz: number): number {
    const fsp = 200 / 3;
    const minLogHz = 1000;
    const minLogMel = minLogHz / fsp;
    const logstep = Math.log(6.4) / 27;
    return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logstep : hz / fsp;
}

function melToHz(mel: number): number {
    const fsp = 200 / 3;
    const minLogHz = 1000;
    const minLogMel = minLogHz / fsp;
    const logstep = Math.log(6.4) / 27;
    return mel >= minLogMel ? minLogHz * Math.exp(logstep * (mel - minLogMel)) : fsp * mel;
}

function buildSparseMelFB(): SparseMelFB {
    const nBins = C.N_FFT / 2 + 1;
    const fftFreqs = new Float32Array(nBins);
    for (let i = 0; i < nBins; i++) fftFreqs[i] = (i * C.SR) / C.N_FFT;

    const mlo = hzToMel(C.FMIN);
    const mhi = hzToMel(C.FMAX);
    const pts = new Float32Array(C.N_MELS + 2);
    for (let i = 0; i < C.N_MELS + 2; i++) {
        pts[i] = melToHz(mlo + ((mhi - mlo) * i) / (C.N_MELS + 1));
    }

    const start = new Int32Array(C.N_MELS);
    const end = new Int32Array(C.N_MELS);
    const offset = new Int32Array(C.N_MELS);
    const packed: number[] = [];

    for (let m = 0; m < C.N_MELS; m++) {
        const lo = pts[m];
        const ce = pts[m + 1];
        const hi = pts[m + 2];
        const enorm = 2 / (hi - lo);
        let first = -1;
        let last = -1;
        offset[m] = packed.length;
        for (let k = 0; k < nBins; k++) {
            const f = fftFreqs[k];
            const w = Math.min((f - lo) / (ce - lo), (hi - f) / (hi - ce));
            if (w > 0) {
                if (first === -1) first = k;
                last = k + 1;
                packed.push(w * enorm);
            } else if (first !== -1) {
                break;
            }
        }
        start[m] = first === -1 ? 0 : first;
        end[m] = last === -1 ? 0 : last;
    }

    return { start, end, offset, weights: Float32Array.from(packed) };
}

function buildWindow(): Float32Array {
    const w = new Float32Array(C.N_FFT);
    const off = (C.N_FFT - C.WIN) >> 1;
    for (let n = 0; n < C.WIN; n++) {
        w[off + n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / C.WIN);
    }
    return w;
}

// Precomputed bit-reversal & twiddle tables for 512-pt Radix-2 FFT
const FFT_BITREV = (() => {
    const n = C.N_FFT;
    const rev = new Uint16Array(n);
    for (let i = 0; i < n; i++) {
        let x = i, r = 0;
        for (let b = 0; b < 9; b++) {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        rev[i] = r;
    }
    return rev;
})();

const FFT_COS = new Float32Array(C.N_FFT >> 1);
const FFT_SIN = new Float32Array(C.N_FFT >> 1);
for (let i = 0; i < (C.N_FFT >> 1); i++) {
    const a = (-2 * Math.PI * i) / C.N_FFT;
    FFT_COS[i] = Math.cos(a);
    FFT_SIN[i] = Math.sin(a);
}

function fft512(re: Float32Array, im: Float32Array): void {
    const n = C.N_FFT;
    for (let i = 0; i < n; i++) {
        const j = FFT_BITREV[i];
        if (i < j) {
            const tr = re[i]; re[i] = re[j]; re[j] = tr;
            const ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (let len = 2; len <= n; len <<= 1) {
        const half = len >> 1;
        const step = n / len;
        for (let i = 0; i < n; i += len) {
            for (let k = 0; k < half; k++) {
                const twIdx = k * step;
                const wr = FFT_COS[twIdx];
                const wi = FFT_SIN[twIdx];
                const a = i + k;
                const b = a + half;
                const vr = re[b] * wr - im[b] * wi;
                const vi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - vr;
                im[b] = im[a] - vi;
                re[a] += vr;
                im[a] += vi;
            }
        }
    }
}

function reflectIndex(x: Float32Array, i: number): number {
    const N = x.length;
    if (N <= 1) return N === 1 ? x[0] : 0;
    while (i < 0 || i >= N) {
        if (i < 0) i = -i;
        if (i >= N) i = 2 * N - 2 - i;
    }
    return x[i];
}

class FastStreamingMel {
    private fb: SparseMelFB;
    private win: Float32Array;
    private prev = 0;
    private buf = new Float32Array(4096);
    private bufLen = 0;
    private started = false;
    private re = new Float32Array(C.N_FFT);
    private im = new Float32Array(C.N_FFT);
    private power = new Float32Array(C.N_FFT / 2 + 1);

    constructor(fb: SparseMelFB, win: Float32Array) {
        this.fb = fb;
        this.win = win;
    }

    push(x: Float32Array, outFrames: Float32Array[]): void {
        if (x.length === 0) return;
        const y = new Float32Array(x.length);
        y[0] = x[0] - C.PREEMPH * this.prev;
        for (let i = 1; i < x.length; i++) {
            y[i] = x[i] - C.PREEMPH * x[i - 1];
        }
        this.prev = x[x.length - 1];

        const pad = C.N_FFT >> 1;
        const addLen = y.length + (!this.started ? pad : 0);
        const needLen = this.bufLen + addLen;
        if (needLen > this.buf.length) {
            const newCap = Math.max(needLen, this.buf.length * 2, 4096);
            const nb = new Float32Array(newCap);
            nb.set(this.buf.subarray(0, this.bufLen), 0);
            this.buf = nb;
        }

        let writePos = this.bufLen;
        if (!this.started) {
            for (let j = 0; j < pad; j++) {
                this.buf[writePos + j] = reflectIndex(y, j - pad);
            }
            writePos += pad;
            this.started = true;
        }
        this.buf.set(y, writePos);
        this.bufLen = needLen;

        const { start, end, offset, weights } = this.fb;
        const win = this.win;
        const re = this.re;
        const im = this.im;
        const power = this.power;
        const nBins = C.N_FFT / 2 + 1;
        let off = 0;

        while (this.bufLen - off >= C.N_FFT) {
            for (let k = 0; k < C.N_FFT; k++) {
                re[k] = this.buf[off + k] * win[k];
                im[k] = 0;
            }
            fft512(re, im);
            for (let b = 0; b < nBins; b++) {
                power[b] = re[b] * re[b] + im[b] * im[b];
            }
            const mel = new Float32Array(C.N_MELS);
            for (let m = 0; m < C.N_MELS; m++) {
                const s = start[m];
                const e = end[m];
                let wIdx = offset[m];
                let acc = 0;
                for (let b = s; b < e; b++, wIdx++) {
                    acc += weights[wIdx] * power[b];
                }
                mel[m] = Math.log(acc + C.LOG_GUARD);
            }
            outFrames.push(mel);
            off += C.HOP;
        }

        if (off > 0) {
            const remaining = this.bufLen - off;
            this.buf.copyWithin(0, off, off + remaining);
            this.bufLen = remaining;
        }
    }
}

function detok(ids: number[], vocab: string[]): { text: string; lang: string | null } {
    const parts: string[] = [];
    for (let i = 0; i < ids.length; i++) {
        const t = vocab[ids[i]];
        if (t) parts.push(t);
    }
    let s = parts.join('').replace(/\u2581/g, ' ');
    let lang: string | null = null;
    const m = s.match(/\s*<([a-z]{2}-[A-Za-z]{2,3})>\s*$/);
    if (m) {
        lang = m[1];
        s = s.slice(0, m.index);
    }
    s = s.replace(/<[a-z]{2}-[A-Za-z]{2,3}>/g, '').trim();
    return { text: s.trim(), lang };
}

// ─── Decoder State & Beam Pool Types ───────────────────────────────────────────
interface RnntState {
    langId: number;
    cch: Float32Array;
    cct: Float32Array;
    cchTensor: OrtType.Tensor | null;
    cctTensor: OrtType.Tensor | null;
    ccl: number;
    h: Float32Array;
    c: Float32Array;
    decOut: Float32Array;
    emitted: number[];
}

interface BeamHyp {
    h: Float32Array;
    c: Float32Array;
    decOut: Float32Array;
    emitted: number[];
    score: number;
}

interface StreamingSession {
    langId: number;
    state: RnntState | null;
    mel: FastStreamingMel | null;
    frames: Float32Array[];
    frameOffset: number;
    consumed: number;
    started: boolean;
    perf: {
        start: number;
        melMs: number;
        encMs: number;
        previewMs: number;
        jointMs: number;
        decMs: number;
        blocks: number;
        previews: number;
        audioSamples: number;
    };
}

interface GpuEncBindings {
    audio: { buf: any; tensor: OrtType.Tensor };
    length: { buf: any; tensor: OrtType.Tensor };
    cacheLen: { buf: any; tensor: OrtType.Tensor };
    lang: { buf: any; tensor: OrtType.Tensor };
}

// ─── Native Optimized Nemotron ASR Engine (onnxruntime-web@1.31.1 + JSPI) ──────
class NativeNemotronEngine {
    private encSession: OrtType.InferenceSession | null = null;
    private decSession: OrtType.InferenceSession | null = null;
    private jointSession: OrtType.InferenceSession | null = null;
    private vocab: string[] | null = null;
    private melFB: SparseMelFB | null = null;
    private win: Float32Array | null = null;

    private profile: ProfileName = 'NORMAL';
    private beamWidth = 1;
    private newFrames = 56;
    private encIn = 65;

    private gpuEnc: GpuEncBindings | null = null;
    private encBuf: Float32Array | null = null;
    private encFrameBuf = new Float32Array(C.D_MODEL);

    // Reusable single-element buffers (zero allocation per step)
    private lengthArr = new BigInt64Array(1);
    private cclArr = new BigInt64Array(1);
    private langArr = new BigInt64Array(1);
    private singleTokenBuf = new BigInt64Array(1);
    private singleTokenTensor: OrtType.Tensor | null = null;
    private jointEncBuf = new Float32Array(C.D_MODEL);
    private jointDecBuf = new Float32Array(C.DEC_HID);
    private jointEncTensor: OrtType.Tensor | null = null;
    private jointDecTensor: OrtType.Tensor | null = null;

    // Reusable beam search buffers
    private beamPools: Record<number, { pool: BeamHyp[]; idx: number }> = {};
    private batchEnc = new Float32Array(0);
    private batchDec = new Float32Array(0);
    private batchH = new Float32Array(0);
    private batchC = new Float32Array(0);
    private batchTgt = new BigInt64Array(0);

    // Worker queue & streaming state
    private session: StreamingSession | null = null;
    private loading = false;
    private isProcessing = false;
    private abortCurrent = false;
    private processingQueue: Array<{ audioData: Float32Array; asrLanguage: string; promptLanguage: string; isFinal: boolean }> = [];
    private lastProcessedIndex = 0;
    private lastEmittedPartial = '';
    private lastPartialPostTime = 0;
    private lastPreviewTime = 0;

    private applyProfile(name: ProfileName) {
        const p = PROFILES[name] || PROFILES.NORMAL;
        this.profile = name;
        this.newFrames = p.newFrames;
        this.encIn = C.CACHE_FRAMES + p.newFrames;
    }

    private getEncBuf(): Float32Array {
        const sz = this.encIn * C.N_MELS;
        if (!this.encBuf || this.encBuf.length !== sz) {
            this.encBuf = new Float32Array(sz);
        }
        return this.encBuf;
    }

    private releaseEncoderGpuBuffers() {
        if (!this.gpuEnc) return;
        for (const key of ['audio', 'length', 'cacheLen', 'lang'] as const) {
            const entry = this.gpuEnc[key];
            if (entry) {
                try { entry.tensor?.dispose?.(); } catch {}
                try { entry.buf?.destroy?.(); } catch {}
            }
        }
        this.gpuEnc = null;
    }

    private initEncoderGpuBuffers() {
        const d = (ort?.env?.webgpu as any)?.device;
        if (!d) {
            this.gpuEnc = null;
            return;
        }
        this.releaseEncoderGpuBuffers();
        const T = this.encIn;
        const gpuUsage = (globalThis as any).GPUBufferUsage;
        const usage = gpuUsage
            ? (gpuUsage.COPY_DST | gpuUsage.COPY_SRC | gpuUsage.STORAGE)
            : (0x0008 | 0x0004 | 0x0080);

        const audioSize = T * C.N_MELS * 4;
        const audioBuf = d.createBuffer({
            size: Math.ceil(audioSize / 16) * 16,
            usage,
        });
        const audioTensor = (ort.Tensor as any).fromGpuBuffer(audioBuf, {
            dataType: 'float32',
            dims: [1, T, C.N_MELS],
        });

        const mkI64 = () => {
            const buf = d.createBuffer({ size: 16, usage });
            return {
                buf,
                tensor: (ort.Tensor as any).fromGpuBuffer(buf, { dataType: 'int64', dims: [1] }),
            };
        };

        this.gpuEnc = {
            audio: { buf: audioBuf, tensor: audioTensor },
            length: mkI64(),
            cacheLen: mkI64(),
            lang: mkI64(),
        };
    }

    private async fetchBytes(name: string): Promise<Uint8Array> {
        const url = C.BASE + name;
        const cache = 'caches' in self ? await caches.open(C.CACHE_NAME) : null;
        if (cache) {
            const hit = await cache.match(url);
            if (hit) {
                post({ type: 'progress', payload: { status: 'progress', file: `${name} (cached)`, progress: 100 } });
                return new Uint8Array(await hit.arrayBuffer());
            }
        }

        post({ type: 'log', payload: `Nemotron downloading ${name}...` });
        const resp = await fetch(url, { cache: 'no-store' });
        if (!resp.ok || !resp.body) {
            throw new Error(`HTTP ${resp.status || '?'} fetching ${name}`);
        }
        const total = Number(resp.headers.get('content-length')) || 0;
        const reader = resp.body.getReader();
        const chunks: Uint8Array[] = [];
        let loaded = 0;
        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            if (value) {
                chunks.push(value);
                loaded += value.byteLength;
                const percent = total > 0 ? (loaded / total) * 100 : 50;
                post({ type: 'progress', payload: { status: 'progress', file: name, progress: percent } });
            }
        }
        const buf = new Uint8Array(loaded);
        let off = 0;
        for (const c of chunks) {
            buf.set(c, off);
            off += c.byteLength;
        }
        if (cache) {
            try {
                await cache.put(url, new Response(buf, {
                    headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(loaded) },
                }));
            } catch {}
        }
        return buf;
    }

    private async createEncoderSession() {
        this.releaseEncoderGpuBuffers();
        if (this.encSession) {
            try { await (this.encSession as any).release?.(); } catch {}
            this.encSession = null;
        }

        const p = PROFILES[this.profile];
        let modelBytes: Uint8Array | null = await this.fetchBytes(p.encoder);
        let dataBytes: Uint8Array | null = await this.fetchBytes(p.encoderData);

        this.encSession = await ort.InferenceSession.create(modelBytes, {
            executionProviders: [{ name: 'webgpu' } as any],
            graphOptimizationLevel: 'all',
            freeDimensionOverrides: { time: this.encIn },
            externalData: [{ path: p.encoderData, data: dataBytes }],
            preferredOutputLocation: {
                outputs: 'cpu',
                cache_last_channel_next: 'gpu-buffer',
                cache_last_time_next: 'gpu-buffer',
                cache_last_channel_len_next: 'cpu',
                encoded_lengths: 'cpu',
            },
        } as any);
        modelBytes = null;
        dataBytes = null;

        this.initEncoderGpuBuffers();

        // Warmup encoder shaders on the pinned freeDimensionOverrides shape
        try {
            post({ type: 'log', payload: `Nemotron warming up ${this.profile} encoder (T=${this.encIn})...` });
            const wu = await this.newState(101);
            this.getEncBuf().fill(0);
            await this.encoderStep(wu, this.encIn - C.CACHE_FRAMES, null, false);
            try { wu.cchTensor?.dispose?.(); } catch {}
            try { wu.cctTensor?.dispose?.(); } catch {}
        } catch (e) {
            console.warn('[Nemotron] Encoder warmup skipped:', e);
        }
    }

    async load(payload: { asrProfile?: string; asrBeamWidth?: number }) {
        if (this.loading) return;

        const validProfiles: ProfileName[] = ['TURBO', 'FAST', 'BALANCED', 'NORMAL', 'HIGH'];
        const profile: ProfileName = validProfiles.includes(payload.asrProfile as ProfileName)
            ? (payload.asrProfile as ProfileName)
            : 'NORMAL';
        const beamWidth = Math.max(1, payload.asrBeamWidth || 1);

        if (this.encSession && this.decSession && this.jointSession && this.profile === profile && this.beamWidth === beamWidth) {
            post({ type: 'loaded', payload: true });
            return;
        }

        this.loading = true;
        try {
            if (this.encSession && this.decSession && this.jointSession) {
                if (this.profile !== profile) {
                    post({ type: 'log', payload: `Switching Nemotron ASR profile to ${profile}...` });
                    this.applyProfile(profile);
                    await this.createEncoderSession();
                }
                this.beamWidth = beamWidth;
                this.resetSessionState();
                post({ type: 'loaded', payload: true });
                post({ type: 'log', payload: `Nemotron ASR updated (Profile: ${profile}, Beam: ${beamWidth}).` });
                return;
            }

            if (typeof navigator === 'undefined' || !(navigator as any).gpu) {
                throw new Error('WebGPU is required for Nemotron ASR, but navigator.gpu is not available.');
            }

            post({ type: 'log', payload: `Initializing Native Nemotron ASR (ORT 1.31.1, Profile: ${profile}, Beam: ${beamWidth})...` });

            ort = await getOrt();
            configureOrtEnv(ort);
            this.applyProfile(profile);
            this.beamWidth = beamWidth;

            const vocabBytes = await this.fetchBytes('vocab.txt');
            this.vocab = new TextDecoder().decode(vocabBytes).split('\n').map(l => l.replace(/ \d+$/, ''));
            this.melFB = buildSparseMelFB();
            this.win = buildWindow();

            // Create CPU WASM sessions for lightweight LSTM decoder & joint network (multi-threaded when COI is active)
            {
                let decModel: Uint8Array | null = await this.fetchBytes('decoder.onnx');
                let decData: Uint8Array | null = await this.fetchBytes('decoder.onnx.data');
                this.decSession = await ort.InferenceSession.create(decModel, {
                    executionProviders: ['wasm'],
                    graphOptimizationLevel: 'all',
                    enableCpuMemArena: true,
                    externalData: [{ path: 'decoder.onnx.data', data: decData }],
                } as any);
                decModel = null;
                decData = null;
            }
            {
                let jointModel: Uint8Array | null = await this.fetchBytes('joint.onnx');
                let jointData: Uint8Array | null = await this.fetchBytes('joint.onnx.data');
                this.jointSession = await ort.InferenceSession.create(jointModel, {
                    executionProviders: ['wasm'],
                    graphOptimizationLevel: 'all',
                    enableCpuMemArena: true,
                    externalData: [{ path: 'joint.onnx.data', data: jointData }],
                } as any);
                jointModel = null;
                jointData = null;
            }

            this.singleTokenTensor = new ort.Tensor('int64', this.singleTokenBuf, [1, 1]);
            this.jointEncTensor = new ort.Tensor('float32', this.jointEncBuf, [1, 1, C.D_MODEL]);
            this.jointDecTensor = new ort.Tensor('float32', this.jointDecBuf, [1, 1, C.DEC_HID]);

            await this.createEncoderSession();

            post({ type: 'loaded', payload: true });
            post({ type: 'log', payload: `Native Nemotron ASR loaded on WebGPU (ORT 1.31.1, Profile: ${profile}, Beam: ${beamWidth}).` });
        } catch (error: any) {
            console.error('[Nemotron Load Error]:', error);
            post({ type: 'error', payload: `Error loading Nemotron model: ${error?.message || error}` });
            await this.releaseAllSessions();
        } finally {
            this.loading = false;
        }
    }

    private async releaseAllSessions() {
        this.resetSessionState();
        this.releaseEncoderGpuBuffers();
        try { await (this.encSession as any)?.release?.(); } catch {}
        try { await (this.decSession as any)?.release?.(); } catch {}
        try { await (this.jointSession as any)?.release?.(); } catch {}
        this.encSession = null;
        this.decSession = null;
        this.jointSession = null;
        this.singleTokenTensor = null;
        this.jointEncTensor = null;
        this.jointDecTensor = null;
    }

    private resetSessionState() {
        if (this.session?.state) {
            try { this.session.state.cchTensor?.dispose?.(); } catch {}
            try { this.session.state.cctTensor?.dispose?.(); } catch {}
        }
        this.session = null;
        this.lastProcessedIndex = 0;
        this.lastEmittedPartial = '';
        this.lastPartialPostTime = 0;
        this.lastPreviewTime = 0;
    }

    // ─── RNN-T Core Step Functions (Zero-leak strict .dispose()) ───────────────
    private async newState(langId: number): Promise<RnntState> {
        const s: RnntState = {
            langId,
            cch: new Float32Array(C.LAYERS * 56 * C.D_MODEL),
            cct: new Float32Array(C.LAYERS * C.D_MODEL * 8),
            cchTensor: null,
            cctTensor: null,
            ccl: 0,
            h: new Float32Array(C.DEC_LAYERS * C.DEC_HID),
            c: new Float32Array(C.DEC_LAYERS * C.DEC_HID),
            decOut: new Float32Array(C.DEC_HID),
            emitted: [],
        };
        await this.decoderStep(s, C.BLANK, null);
        return s;
    }

    private async decoderStep(s: RnntState, token: number, perf: StreamingSession['perf'] | null): Promise<void> {
        const t0 = performance.now();
        this.singleTokenBuf[0] = BigInt(token);
        const hIn = new ort.Tensor('float32', s.h, [C.DEC_LAYERS, 1, C.DEC_HID]);
        const cIn = new ort.Tensor('float32', s.c, [C.DEC_LAYERS, 1, C.DEC_HID]);
        const r = await this.decSession!.run({
            targets: this.singleTokenTensor!,
            h_in: hIn,
            c_in: cIn,
        });
        s.h.set(r.h_out.data as Float32Array);
        s.c.set(r.c_out.data as Float32Array);
        s.decOut.set(r.decoder_output.data as Float32Array);
        r.h_out.dispose();
        r.c_out.dispose();
        r.decoder_output.dispose();
        if (perf) perf.decMs += performance.now() - t0;
    }

    private async jointArgmax(s: RnntState, encFrame: Float32Array, perf: StreamingSession['perf'] | null): Promise<number> {
        const t0 = performance.now();
        this.jointEncBuf.set(encFrame);
        this.jointDecBuf.set(s.decOut);
        const r = await this.jointSession!.run({
            encoder_output: this.jointEncTensor!,
            decoder_output: this.jointDecTensor!,
        });
        const logits = r.joint_output.data as Float32Array;
        if (C.BLANK_PENALTY > 0) logits[C.BLANK] -= C.BLANK_PENALTY;

        let best = 0;
        let bv = logits[0];
        let second = -1;
        let sv = -Infinity;
        for (let i = 1; i < C.VOCAB; i++) {
            const v = logits[i];
            if (v > bv) {
                second = best;
                sv = bv;
                best = i;
                bv = v;
            } else if (v > sv) {
                second = i;
                sv = v;
            }
        }
        r.joint_output.dispose();

        if (best === C.BLANK && second >= 0 && C.BLANK_TOP2_THRESHOLD > 0) {
            if (bv - sv < C.BLANK_TOP2_THRESHOLD) best = second;
        }
        if (perf) perf.jointMs += performance.now() - t0;
        return best;
    }

    private async greedyDecode(enc: Float32Array, encT: number, s: RnntState, perf: StreamingSession['perf'] | null): Promise<void> {
        const fbuf = this.encFrameBuf;
        for (let t = 0; t < encT; t++) {
            fbuf.set(enc.subarray(t * C.D_MODEL, (t + 1) * C.D_MODEL));
            let sym = 0;
            while (sym < C.MAX_SYM) {
                const k = await this.jointArgmax(s, fbuf, perf);
                if (k === C.BLANK) break;
                s.emitted.push(k);
                await this.decoderStep(s, k, perf);
                sym++;
            }
        }
    }

    private topK(logits: Float32Array, k: number, blankId: number): Array<{ idx: number; logProb: number }> {
        if (k === 1) {
            let best = -Infinity;
            let bestIdx = -1;
            for (let i = 0; i < logits.length; i++) {
                if (i === blankId) continue;
                const v = logits[i];
                if (v > best) { best = v; bestIdx = i; }
            }
            return [{ idx: bestIdx, logProb: best }];
        }
        const top: Array<{ idx: number; logProb: number }> = new Array(k);
        for (let i = 0; i < k; i++) top[i] = { idx: -1, logProb: -Infinity };
        for (let i = 0; i < logits.length; i++) {
            if (i === blankId) continue;
            const v = logits[i];
            if (v > top[k - 1].logProb) {
                let j = k - 2;
                while (j >= 0 && v > top[j].logProb) {
                    top[j + 1] = top[j];
                    j--;
                }
                top[j + 1] = { idx: i, logProb: v };
            }
        }
        return top.filter(item => item.idx >= 0);
    }

    private ensureBeamPool(bw: number, size: number): { pool: BeamHyp[]; idx: number } {
        let p = this.beamPools[bw];
        if (!p || p.pool.length < size) {
            const pool: BeamHyp[] = [];
            for (let i = 0; i < size; i++) {
                pool.push({
                    h: new Float32Array(C.DEC_LAYERS * C.DEC_HID),
                    c: new Float32Array(C.DEC_LAYERS * C.DEC_HID),
                    decOut: new Float32Array(C.DEC_HID),
                    emitted: [],
                    score: 0,
                });
            }
            p = { pool, idx: 0 };
            this.beamPools[bw] = p;
        }
        return p;
    }

    private async beamDecode(enc: Float32Array, encT: number, s: RnntState, perf: StreamingSession['perf'] | null): Promise<void> {
        const bw = this.beamWidth;
        const perIter = bw * (bw + 2) + 2;
        const pool = this.ensureBeamPool(bw, perIter * Math.max(encT, 64));
        pool.idx = 0;
        const pArr = pool.pool;

        const toBeam = (src: { h: Float32Array; c: Float32Array; decOut: Float32Array; emitted: number[]; score?: number }): BeamHyp => {
            const nb = pArr[pool.idx++];
            nb.h.set(src.h);
            nb.c.set(src.c);
            nb.decOut.set(src.decOut);
            nb.emitted = [...src.emitted];
            nb.score = src.score || 0;
            return nb;
        };

        let beams: BeamHyp[] = [toBeam(s)];
        const hLayer = C.DEC_HID;
        const fbuf = this.encFrameBuf;

        for (let t = 0; t < encT; t++) {
            fbuf.set(enc.subarray(t * C.D_MODEL, (t + 1) * C.D_MODEL));
            const B = beams.length;

            const encLen = B * C.D_MODEL;
            if (this.batchEnc.length < encLen) this.batchEnc = new Float32Array(encLen + 4096);
            const encBuf = this.batchEnc.subarray(0, encLen);
            for (let b = 0; b < B; b++) encBuf.set(fbuf, b * C.D_MODEL);

            const decLen = B * C.DEC_HID;
            if (this.batchDec.length < decLen) this.batchDec = new Float32Array(decLen + 4096);
            const decBuf = this.batchDec.subarray(0, decLen);
            for (let b = 0; b < B; b++) decBuf.set(beams[b].decOut, b * C.DEC_HID);

            const jt0 = performance.now();
            const jr = await this.jointSession!.run({
                encoder_output: new ort.Tensor('float32', encBuf, [B, 1, C.D_MODEL]),
                decoder_output: new ort.Tensor('float32', decBuf, [B, 1, C.DEC_HID]),
            });
            const allLogits = jr.joint_output.data as Float32Array;
            if (perf) perf.jointMs += performance.now() - jt0;

            const candidates: BeamHyp[] = [];
            const pd: Array<{ beam: BeamHyp; token: number; hi: Float32Array; ci: Float32Array }> = [];

            for (let b = 0; b < B; b++) {
                const off = b * C.VOCAB;
                const logits = allLogits.subarray(off, off + C.VOCAB);
                const top = this.topK(logits, bw, C.BLANK);

                for (const { idx, logProb } of top) {
                    const nb = toBeam(beams[b]);
                    nb.emitted.push(idx);
                    nb.score += logProb;
                    pd.push({ beam: nb, token: idx, hi: beams[b].h, ci: beams[b].c });
                    candidates.push(nb);
                }

                const bb = toBeam(beams[b]);
                bb.score += logits[C.BLANK] - C.BLANK_PENALTY;
                candidates.push(bb);
            }
            jr.joint_output.dispose();

            if (pd.length > 0) {
                const dt0 = performance.now();
                const N = pd.length;
                if (this.batchTgt.length < N) this.batchTgt = new BigInt64Array(N + 16);
                if (this.batchH.length < C.DEC_LAYERS * N * hLayer) this.batchH = new Float32Array(C.DEC_LAYERS * (N + 16) * hLayer);
                if (this.batchC.length < C.DEC_LAYERS * N * hLayer) this.batchC = new Float32Array(C.DEC_LAYERS * (N + 16) * hLayer);
                const tgt = this.batchTgt.subarray(0, N);
                const hBuf = this.batchH.subarray(0, C.DEC_LAYERS * N * hLayer);
                const cBuf = this.batchC.subarray(0, C.DEC_LAYERS * N * hLayer);

                for (let i = 0; i < N; i++) {
                    tgt[i] = BigInt(pd[i].token);
                    for (let l = 0; l < C.DEC_LAYERS; l++) {
                        const srcOff = l * hLayer;
                        const dstOff = l * N * hLayer + i * hLayer;
                        hBuf.set(pd[i].hi.subarray(srcOff, srcOff + hLayer), dstOff);
                        cBuf.set(pd[i].ci.subarray(srcOff, srcOff + hLayer), dstOff);
                    }
                }

                const dr = await this.decSession!.run({
                    targets: new ort.Tensor('int64', tgt, [N, 1]),
                    h_in: new ort.Tensor('float32', hBuf, [C.DEC_LAYERS, N, hLayer]),
                    c_in: new ort.Tensor('float32', cBuf, [C.DEC_LAYERS, N, hLayer]),
                });

                const hOut = dr.h_out.data as Float32Array;
                const cOut = dr.c_out.data as Float32Array;
                const dOut = dr.decoder_output.data as Float32Array;

                for (let i = 0; i < N; i++) {
                    for (let l = 0; l < C.DEC_LAYERS; l++) {
                        const srcOff = l * N * hLayer + i * hLayer;
                        pd[i].beam.h.set(hOut.subarray(srcOff, srcOff + hLayer), l * hLayer);
                        pd[i].beam.c.set(cOut.subarray(srcOff, srcOff + hLayer), l * hLayer);
                    }
                    pd[i].beam.decOut.set(dOut.subarray(i * hLayer, (i + 1) * hLayer));
                }
                dr.h_out.dispose();
                dr.c_out.dispose();
                dr.decoder_output.dispose();
                if (perf) perf.decMs += performance.now() - dt0;
            }

            candidates.sort((a, b) => b.score - a.score);
            beams = candidates.slice(0, bw);
        }

        beams.sort((a, b) => b.score - a.score);
        const best = beams[0];
        s.h.set(best.h);
        s.c.set(best.c);
        s.decOut.set(best.decOut);
        s.emitted = best.emitted;
    }

    private runEncoderRaw(length: number, s: RnntState): Promise<Record<string, OrtType.Tensor>> {
        this.lengthArr[0] = BigInt(length);
        this.cclArr[0] = BigInt(s.ccl);
        this.langArr[0] = BigInt(s.langId);

        const cchInput = s.cchTensor || new ort.Tensor('float32', s.cch, [1, C.LAYERS, 56, C.D_MODEL]);
        const cctInput = s.cctTensor || new ort.Tensor('float32', s.cct, [1, C.LAYERS, C.D_MODEL, 8]);

        if (this.gpuEnc) {
            const d = (ort.env.webgpu as any).device;
            const g = this.gpuEnc;
            d.queue.writeBuffer(g.audio.buf, 0, this.getEncBuf());
            d.queue.writeBuffer(g.length.buf, 0, this.lengthArr);
            d.queue.writeBuffer(g.cacheLen.buf, 0, this.cclArr);
            d.queue.writeBuffer(g.lang.buf, 0, this.langArr);
            return this.encSession!.run({
                audio_signal: g.audio.tensor,
                length: g.length.tensor,
                cache_last_channel: cchInput,
                cache_last_time: cctInput,
                cache_last_channel_len: g.cacheLen.tensor,
                lang_id: g.lang.tensor,
            });
        }

        return this.encSession!.run({
            audio_signal: new ort.Tensor('float32', this.getEncBuf(), [1, this.encIn, C.N_MELS]),
            length: new ort.Tensor('int64', this.lengthArr, [1]),
            cache_last_channel: cchInput,
            cache_last_time: cctInput,
            cache_last_channel_len: new ort.Tensor('int64', this.cclArr, [1]),
            lang_id: new ort.Tensor('int64', this.langArr, [1]),
        });
    }

    private async encoderStep(
        s: RnntState,
        length: number,
        perf: StreamingSession['perf'] | null,
        runDecode: boolean = true
    ): Promise<void> {
        const t0 = performance.now();
        const er = await this.runEncoderRaw(length, s);
        if (perf) {
            perf.encMs += performance.now() - t0;
            perf.blocks++;
        }

        const enc = new Float32Array(er.outputs.data as Float32Array);
        const encT = er.outputs.dims[1];
        s.ccl = Number((er.cache_last_channel_len_next.data as BigInt64Array)[0]);

        // Dispose CPU outputs immediately
        try { er.outputs.dispose(); } catch {}
        try { er.cache_last_channel_len_next.dispose(); } catch {}
        try { er.encoded_lengths?.dispose?.(); } catch {}

        // Swap GPU-resident cache tensors: dispose old, keep new
        if (s.cchTensor) try { s.cchTensor.dispose(); } catch {}
        if (s.cctTensor) try { s.cctTensor.dispose(); } catch {}
        s.cchTensor = er.cache_last_channel_next;
        s.cctTensor = er.cache_last_time_next;

        if (!runDecode) return;

        if (this.beamWidth <= 1) {
            await this.greedyDecode(enc, encT, s, perf);
        } else {
            await this.beamDecode(enc, encT, s, perf);
        }
    }

    private fillEncBufFromSession(sess: StreamingSession): void {
        const base = sess.consumed;
        const buf = this.getEncBuf();
        const frames = sess.frames;
        const frameOffset = sess.frameOffset;
        for (let i = 0; i < this.encIn; i++) {
            const gi = base - C.CACHE_FRAMES + i;
            const li = gi - frameOffset;
            const fr = gi >= 0 && li >= 0 && li < frames.length ? frames[li] : null;
            const dstOff = i * C.N_MELS;
            if (fr) {
                buf.set(fr, dstOff);
            } else {
                buf.fill(0, dstOff, dstOff + C.N_MELS);
            }
        }
    }

    private async runSessionBlock(sess: StreamingSession, validNew: number): Promise<void> {
        this.fillEncBufFromSession(sess);
        await this.encoderStep(sess.state!, C.CACHE_FRAMES + validNew, sess.perf, true);
        sess.consumed += this.newFrames;
        const keepFrom = sess.consumed - C.CACHE_FRAMES;
        if (keepFrom > sess.frameOffset) {
            sess.frames.splice(0, keepFrom - sess.frameOffset);
            sess.frameOffset = keepFrom;
        }
    }

    /**
     * Non-destructive speculative lookahead on unconsumed mel frames.
     * Strictly gated: NEVER runs when remaining < 20 frames or right after a committed block.
     */
    private async runSpeculativePreview(sess: StreamingSession, shouldConvertToTraditional: boolean): Promise<string> {
        const s = sess.state;
        if (!s || !this.encSession || !this.vocab) return '';

        const remaining = sess.frames.length + sess.frameOffset - sess.consumed;
        if (remaining < 20) {
            const committedText = detok(s.emitted, this.vocab).text || '';
            return shouldConvertToTraditional ? toTraditionalChinese(committedText) : committedText;
        }

        const t0 = performance.now();
        this.fillEncBufFromSession(sess);
        const previewValidNew = Math.min(this.newFrames, remaining + 16);
        const er = await this.runEncoderRaw(C.CACHE_FRAMES + previewValidNew, s);

        // Dispose ALL temporary preview GPU & CPU outputs so committed s.cchTensor/s.cctTensor stay untouched
        const enc = new Float32Array(er.outputs.data as Float32Array);
        const encT = er.outputs.dims[1];
        try { er.outputs.dispose(); } catch {}
        try { er.cache_last_channel_next?.dispose?.(); } catch {}
        try { er.cache_last_time_next?.dispose?.(); } catch {}
        try { er.cache_last_channel_len_next?.dispose?.(); } catch {}
        try { er.encoded_lengths?.dispose?.(); } catch {}

        const previewState: RnntState = {
            langId: s.langId,
            cch: s.cch,
            cct: s.cct,
            cchTensor: null,
            cctTensor: null,
            ccl: s.ccl,
            h: s.h.slice(),
            c: s.c.slice(),
            decOut: s.decOut.slice(),
            emitted: [...s.emitted],
        };

        await this.greedyDecode(enc, encT, previewState, null);
        sess.perf.previewMs += performance.now() - t0;
        sess.perf.previews++;

        const { text } = detok(previewState.emitted, this.vocab);
        return shouldConvertToTraditional ? toTraditionalChinese(text) : text;
    }

    /**
     * Trims trailing silence beyond 0.2s (3200 samples) from the final unconsumed audio slice
     * so VAD's 1.15s~1.35s silence hangover doesn't trigger extra 690MB encoder blocks at speech-end.
     */
    private trimTrailingSilence(samples: Float32Array, threshold: number = 0.006): Float32Array {
        const win = 800; // 50ms at 16kHz
        let lastActiveEnd = samples.length;
        while (lastActiveEnd > 3200) {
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

    // ─── Public Transcription Entrypoint & Queue ───────────────────────────────
    async transcribe(audioData: Float32Array, asrLanguage: string, promptLanguage: string, isFinal: boolean = true) {
        if (!this.encSession || !this.decSession || !this.jointSession) {
            post({ type: 'error', payload: 'Nemotron engine not initialized.' });
            return;
        }

        // Keep only final requests in queue; latest interim audioData supersedes older queued interim items
        this.processingQueue = this.processingQueue.filter(req => req.isFinal);
        this.processingQueue.push({ audioData, asrLanguage, promptLanguage, isFinal });
        this.processQueue();
    }

    private resolveLangId(asrLanguage: string): number {
        if (!asrLanguage || asrLanguage === 'auto') return 101;
        if (asrLanguage.startsWith('zh')) return 4;
        if (asrLanguage === 'en' || asrLanguage === 'en-US') return 0;
        if (asrLanguage === 'en-GB') return 1;
        if (asrLanguage === 'es-ES') return 2;
        if (asrLanguage === 'es') return 3;
        if (asrLanguage === 'fr') return 8;
        if (asrLanguage === 'de') return 9;
        if (asrLanguage === 'ja') return 10;
        if (asrLanguage === 'ru') return 11;
        if (asrLanguage === 'ko') return 14;
        if (asrLanguage === 'it') return 15;
        return 101;
    }

    private async processQueue() {
        if (this.isProcessing || this.processingQueue.length === 0) return;

        this.isProcessing = true;
        this.abortCurrent = false;
        const { audioData, asrLanguage, promptLanguage, isFinal } = this.processingQueue.shift()!;
        const shouldConvertToTraditional = isTraditionalChinese(promptLanguage) || isTraditionalChinese(asrLanguage);

        try {
            const langId = this.resolveLangId(asrLanguage);

            // New utterance detected (buffer length reset)
            if (audioData.length < this.lastProcessedIndex) {
                this.resetSessionState();
            }

            if (!this.session) {
                this.session = {
                    langId,
                    state: null,
                    mel: null,
                    frames: [],
                    frameOffset: 0,
                    consumed: 0,
                    started: false,
                    perf: {
                        start: performance.now(),
                        melMs: 0,
                        encMs: 0,
                        previewMs: 0,
                        jointMs: 0,
                        decMs: 0,
                        blocks: 0,
                        previews: 0,
                        audioSamples: 0,
                    },
                };
                this.lastProcessedIndex = 0;
                this.lastEmittedPartial = '';
                this.lastPartialPostTime = 0;
                this.lastPreviewTime = 0;
            }

            const finalStartT = isFinal ? performance.now() : 0;
            const sess = this.session;
            const rawNewChunk = audioData.subarray(this.lastProcessedIndex);
            const newChunk = isFinal && rawNewChunk.length > 3200
                ? this.trimTrailingSilence(rawNewChunk)
                : rawNewChunk;
            this.lastProcessedIndex = audioData.length;
            sess.perf.audioSamples = audioData.length;

            if (newChunk.length > 0) {
                if (!sess.started) {
                    sess.state = await this.newState(sess.langId);
                    sess.mel = new FastStreamingMel(this.melFB!, this.win!);
                    sess.started = true;
                }

                const melT0 = performance.now();
                sess.mel!.push(newChunk, sess.frames);
                sess.perf.melMs += performance.now() - melT0;

                // Process all full blocks at full speed (NO setTimeout(0) per block!)
                while (sess.frames.length + sess.frameOffset - sess.consumed >= this.newFrames) {
                    if (this.abortCurrent) break;
                    await this.runSessionBlock(sess, this.newFrames);

                    const now = performance.now();
                    if (
                        !this.abortCurrent &&
                        sess.state!.emitted.length > 0 &&
                        (now - this.lastPartialPostTime >= 150 || isFinal === false)
                    ) {
                        const rawBlockText = detok(sess.state!.emitted, this.vocab!).text;
                        if (rawBlockText) {
                            const formatted = shouldConvertToTraditional ? toTraditionalChinese(rawBlockText) : rawBlockText;
                            if (formatted !== this.lastEmittedPartial) {
                                this.lastEmittedPartial = formatted;
                                this.lastPartialPostTime = now;
                                // CRITICAL: keep stillBusy: true while inside loop so App.tsx/vad.worker.ts never floods us!
                                post({ type: 'transcription-partial', payload: { text: formatted, stillBusy: true } });
                            }
                        }
                    }
                }
            }

            if (isFinal) {
                if (sess.started && sess.mel && sess.state) {
                    // Append 160ms trailing silence (16 mel frames) so FastConformer rc=13 flushes the final word
                    const melT0 = performance.now();
                    sess.mel.push(new Float32Array(2560), sess.frames);
                    sess.perf.melMs += performance.now() - melT0;

                    while (sess.frames.length + sess.frameOffset - sess.consumed >= this.newFrames && !this.abortCurrent) {
                        await this.runSessionBlock(sess, this.newFrames);
                    }
                    const remaining = sess.frames.length + sess.frameOffset - sess.consumed;
                    if (remaining > 0 && !this.abortCurrent) {
                        await this.runSessionBlock(sess, Math.min(this.newFrames, remaining));
                    }
                }

                const rawEndText = sess.state ? (detok(sess.state.emitted, this.vocab!).text || '').trim() : '';
                const perf = sess.perf;
                const totalMs = performance.now() - perf.start;
                const finalWaitMs = performance.now() - finalStartT;
                const audioSec = Math.max(0.01, perf.audioSamples / C.SR);
                const computeMs = perf.melMs + perf.encMs + perf.previewMs + perf.jointMs + perf.decMs;
                const computeRtf = computeMs / 1000 / audioSec;

                /*console.log(
                    `[Nemotron Perf] profile=${this.profile} beam=${this.beamWidth} audio=${audioSec.toFixed(1)}s ` +
                    `finalWait=${finalWaitMs.toFixed(0)}ms compute=${computeMs.toFixed(0)}ms (cRTF=${computeRtf.toFixed(3)}) wall=${totalMs.toFixed(0)}ms | ` +
                    `mel=${perf.melMs.toFixed(1)}ms enc=${perf.encMs.toFixed(1)}ms(${perf.blocks} blk) ` +
                    `joint=${perf.jointMs.toFixed(1)}ms dec=${perf.decMs.toFixed(1)}ms`
                );*/

                const prevPartial = this.lastEmittedPartial;
                this.resetSessionState();

                if (!this.abortCurrent) {
                    const finalText = shouldConvertToTraditional ? toTraditionalChinese(rawEndText) : rawEndText;
                    const effectiveFinal = finalText || prevPartial;
                    post({ type: 'transcription', payload: { text: effectiveFinal, isFinal: true } });
                }
            } else if (!this.abortCurrent) {
                // Speculative GPU preview disabled to avoid redundant 690MB encoder passes & thermal throttling.
                // Release isAsrBusy cleanly with the latest committed partial text.
                post({ type: 'transcription-partial', payload: { text: this.lastEmittedPartial, stillBusy: false } });
            }
        } catch (error: any) {
            console.error('[Nemotron Transcription Error]:', error);
            post({ type: 'error', payload: `Nemotron transcription error: ${error?.message || error}` });
            this.resetSessionState();
        } finally {
            this.isProcessing = false;
            this.abortCurrent = false;
            if (this.processingQueue.length > 0) {
                this.processQueue();
            } else {
                post({ type: 'transcription-partial', payload: { text: '', stillBusy: false } });
            }
        }
    }

    async unload() {
        await this.releaseAllSessions();
        this.vocab = null;
        this.melFB = null;
        this.win = null;
        post({ type: 'unloaded', payload: true });
    }

    cancel() {
        this.processingQueue = [];
        if (this.isProcessing) {
            this.abortCurrent = true;
        }
        this.resetSessionState();
        post({ type: 'transcription-partial', payload: { text: '', stillBusy: false } });
    }
}

const engine = new NativeNemotronEngine();

self.onmessage = (event: MessageEvent<WorkerMessage>) => {
    const { type, payload } = event.data;
    switch (type) {
        case 'load':
            engine.load(payload || {});
            break;
        case 'transcribe': {
            const { audio, asrLanguage, promptLanguage, isFinal } = payload;
            if (audio) {
                engine.transcribe(audio, asrLanguage, promptLanguage, isFinal ?? true);
            }
            break;
        }
        case 'unload':
            engine.unload();
            break;
        case 'cancel':
            engine.cancel();
            break;
    }
};
