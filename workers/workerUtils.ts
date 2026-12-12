/**
 * Shared polyfills and lightweight audio helpers for Web Workers.
 */

export function ensureSharedArrayBufferPolyfill(): void {
    if (typeof (globalThis as any).SharedArrayBuffer === 'undefined') {
        (globalThis as any).SharedArrayBuffer = ArrayBuffer;
    }
}

export function installWorkerDomAndAudioPolyfills(): void {
    if (typeof (self as any).HTMLImageElement === 'undefined') {
        (self as any).HTMLImageElement = class HTMLImageElement {};
    }
    if (typeof (self as any).Image === 'undefined') {
        (self as any).Image = (self as any).HTMLImageElement;
    }
    if (typeof (self as any).HTMLVideoElement === 'undefined') {
        (self as any).HTMLVideoElement = class HTMLVideoElement {};
    }

    if (typeof (self as any).AudioContext === 'undefined') {
        const dataViewToString = (view: DataView, offset: number, length: number): string => {
            let result = '';
            for (let i = 0; i < length; i++) {
                result += String.fromCharCode(view.getUint8(offset + i));
            }
            return result;
        };

        class PolyfillAudioBuffer {
            readonly sampleRate: number;
            readonly length: number;
            readonly duration: number;
            readonly numberOfChannels: number;
            private channels: Float32Array[];

            constructor(options: {
                sampleRate: number;
                numberOfChannels: number;
                pcmData: Float32Array[];
            }) {
                this.sampleRate = options.sampleRate;
                this.numberOfChannels = options.numberOfChannels;
                this.channels = options.pcmData;
                this.length = this.channels[0]?.length || 0;
                this.duration = this.length / this.sampleRate;
            }

            getChannelData(channel: number): Float32Array {
                if (channel >= this.numberOfChannels) {
                    throw new Error(`Invalid channel index ${channel}.`);
                }
                return this.channels[channel];
            }
        }

        (self as any).AudioContext = class PolyfillAudioContext {
            decodeAudioData(arrayBuffer: ArrayBuffer): Promise<PolyfillAudioBuffer> {
                return new Promise((resolve, reject) => {
                    try {
                        const view = new DataView(arrayBuffer);

                        if (dataViewToString(view, 0, 4) !== 'RIFF' || dataViewToString(view, 8, 4) !== 'WAVE') {
                            return reject(new DOMException('Invalid WAV file header', 'DataCloneError'));
                        }

                        let fmtChunkOffset = -1;
                        let dataChunkOffset = -1;
                        let dataChunkSize = 0;
                        let offset = 12;
                        while (offset < view.byteLength) {
                            const chunkId = dataViewToString(view, offset, 4);
                            const chunkSize = view.getUint32(offset + 4, true);
                            if (chunkId === 'fmt ') {
                                fmtChunkOffset = offset + 8;
                            } else if (chunkId === 'data') {
                                dataChunkOffset = offset + 8;
                                dataChunkSize = chunkSize;
                            }
                            offset += 8 + chunkSize;
                        }

                        if (fmtChunkOffset === -1 || dataChunkOffset === -1) {
                            return reject(new DOMException('Could not find fmt and data chunks in WAV file', 'DataCloneError'));
                        }

                        const numChannels = view.getUint16(fmtChunkOffset + 2, true);
                        const sampleRate = view.getUint32(fmtChunkOffset + 4, true);
                        const bitsPerSample = view.getUint16(fmtChunkOffset + 14, true);

                        if (bitsPerSample !== 16) {
                            return reject(new DOMException(`Unsupported bitsPerSample: ${bitsPerSample}. Only 16-bit PCM is supported.`, 'NotSupportedError'));
                        }

                        const bytesPerSample = bitsPerSample / 8;
                        const samplesPerChannel = dataChunkSize / (numChannels * bytesPerSample);
                        const pcmData: Float32Array[] = Array.from({ length: numChannels }, () => new Float32Array(samplesPerChannel));
                        const samplesCount = dataChunkSize / bytesPerSample;

                        for (let i = 0; i < samplesCount; i++) {
                            const sampleOffset = dataChunkOffset + i * bytesPerSample;
                            const channel = i % numChannels;
                            const sampleIndex = Math.floor(i / numChannels);
                            const value = view.getInt16(sampleOffset, true);
                            pcmData[channel][sampleIndex] = value / 32768.0;
                        }

                        resolve(new PolyfillAudioBuffer({
                            sampleRate,
                            numberOfChannels: numChannels,
                            pcmData,
                        }));
                    } catch (e) {
                        reject(e);
                    }
                });
            }
        };
    }

    if (typeof (self as any).OfflineAudioContext === 'undefined') {
        (self as any).OfflineAudioContext = (self as any).AudioContext;
    }
}

export function hasSpeechEnergy(audio: Float32Array, startIdx = 0, rmsThreshold = 0.008): boolean {
    const start = Math.max(0, startIdx);
    if (!audio || audio.length - start < 1600) return false;
    const win = 800; // 50ms at 16kHz
    const thresholdSq = rmsThreshold * rmsThreshold * win;
    for (let pos = start; pos + win <= audio.length; pos += win) {
        let sumSq = 0;
        for (let k = pos; k < pos + win; k++) {
            const s = audio[k];
            sumSq += s * s;
        }
        if (sumSq > thresholdSq) return true;
    }
    return false;
}

export function trimTrailingSilence(
    audio: Float32Array,
    sampleRate = 16000,
    silenceThreshold = 0.008,
    keepTailSec = 0.25
): Float32Array {
    const winSize = Math.floor(sampleRate * 0.05);
    const keepSamples = Math.floor(sampleRate * keepTailSec);
    if (audio.length <= keepSamples + winSize) return audio;

    let lastActiveEnd = audio.length;
    for (let end = audio.length; end >= winSize; end -= winSize) {
        let sumSq = 0;
        const start = end - winSize;
        for (let i = start; i < end; i++) {
            const v = audio[i];
            sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / winSize);
        if (rms >= silenceThreshold) {
            lastActiveEnd = Math.min(audio.length, end + keepSamples);
            break;
        }
        lastActiveEnd = start;
    }

    const minKeep = Math.min(audio.length, Math.floor(sampleRate * 0.5));
    const finalEnd = Math.max(minKeep, lastActiveEnd);
    return finalEnd < audio.length ? audio.subarray(0, finalEnd) : audio;
}
