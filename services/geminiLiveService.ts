/**
 * Gemini 4 Live Translate (gemini-4-live-translate) & Gemini 4 Live (gemini-4-live) Service
 * Direct pure client-side WebSocket implementation of Google GenAI Live API (v1beta).
 * This handles real-time microphone stream capture, downsampling to 16kHz PCM,
 * streaming chunks to Gemini over secure WebSocket, parsing the text translation,
 * and queuing/playing back the translated 24kHz PCM audio response in real-time.
 */

export type GeminiLiveModel = 'gemini-4-live-translate' | 'gemini-4-live';

/**
 * Map UI language codes (e.g. zh-TW, zh-HK, en-US, ja-JP) to the exact
 * BCP-47 codes supported by Gemini Live Translate API:
 * - Chinese (Traditional): zh-Hant
 * - Chinese (Simplified): zh-Hans
 * - Other languages: base ISO-639-1 code (en, ja, ko, es, fr, de, ru, it, ...)
 */
export function resolveLiveTranslateLanguageCode(langCode: string): string {
    if (!langCode || langCode === 'auto') {
        return 'zh-Hant';
    }
    const normalized = langCode.trim();
    const lower = normalized.toLowerCase();

    if (lower === 'zh' || lower === 'zh-tw' || lower === 'zh-hk' || lower === 'zh-mo' || lower === 'zh-hant') {
        return 'zh-Hant';
    }
    if (lower === 'zh-cn' || lower === 'zh-sg' || lower === 'zh-hans') {
        return 'zh-Hans';
    }

    // Strip region subtag (e.g., en-US -> en, ja-JP -> ja, ko-KR -> ko)
    const base = lower.split('-')[0];
    return base || 'en';
}

export interface GeminiLiveStartOptions {
    voiceName?: string;
    model?: GeminiLiveModel;
    systemInstruction?: string;
    echoTargetLanguage?: boolean;
    enableAudioPlayback?: boolean;
    useTranslationConfig?: boolean;
    vadSilenceDurationMs?: number;
}

export interface GeminiLiveServiceCallbacks {
    onOpen?: () => void;
    onClose?: (reason: string) => void;
    onError?: (error: string) => void;
    onText?: (text: string) => void;
    onStatusChange?: (status: 'disconnected' | 'connecting' | 'connected' | 'listening') => void;
    onSpeakingChange?: (isSpeaking: boolean) => void;
    onInputTranscription?: (text: string) => void;
    onOutputTranscription?: (text: string) => void;
    onTurnComplete?: () => void;
}

export class GeminiLiveService {
    private ws: WebSocket | null = null;
    private inputAudioCtx: AudioContext | null = null;
    private outputAudioCtx: AudioContext | null = null;
    private micStream: MediaStream | null = null;
    private workletNode: AudioWorkletNode | null = null;
    private workletUrl: string | null = null;
    private callbacks: GeminiLiveServiceCallbacks;
    private sessionId: number = 0;
    
    // Playback state
    private enableAudioPlayback: boolean = false;
    private audioQueue: Float32Array[] = [];
    private nextPlayTime: number = 0;
    private isPlayingAudio: boolean = false;
    private activeSources: AudioBufferSourceNode[] = [];
    private playbackSampleRate = 24000; // Gemini Live API output is 24kHz PCM

    constructor(callbacks: GeminiLiveServiceCallbacks) {
        this.callbacks = callbacks;
    }

    /**
     * Dynamically toggle translated audio playback (e.g., Text-Only mode).
     */
    public setAudioPlaybackEnabled(enabled: boolean): void {
        this.enableAudioPlayback = enabled;
        if (!enabled) {
            this.stopPlayback();
        }
    }

    /**
     * Start Gemini 4 Live Translate (or Gemini 4 Live fallback) session.
     */
    public async start(
        apiKey: string,
        targetLangCode: string,
        optionsOrVoiceName: string | GeminiLiveStartOptions = 'Aoede'
    ): Promise<void> {
        if (!apiKey) {
            throw new Error('Gemini API Key is required for Live Translate.');
        }

        // Ensure any previous session resources are cleaned up before starting a new one
        this.cleanup();
        const activeSessionId = ++this.sessionId;

        const options: GeminiLiveStartOptions = typeof optionsOrVoiceName === 'string'
            ? { voiceName: optionsOrVoiceName }
            : optionsOrVoiceName;

        const voiceName = options.voiceName || 'Aoede';
        const model: GeminiLiveModel = options.model || 'gemini-4-live-translate';
        const systemInstruction = options.systemInstruction;
        const echoTargetLanguage = options.echoTargetLanguage ?? true;
        const useTranslationConfig = options.useTranslationConfig ?? (model === 'gemini-4-live-translate');
        this.enableAudioPlayback = options.enableAudioPlayback ?? false;

        this.updateStatus('connecting');

        const wsUrl = `wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent?key=${apiKey}`;

        try {
            this.ws = new WebSocket(wsUrl);
            this.ws.binaryType = 'blob';

            this.ws.onopen = () => {
                this.updateStatus('connected');
                this.sendSetup({
                    model,
                    targetLangCode,
                    voiceName,
                    systemInstruction,
                    echoTargetLanguage,
                    useTranslationConfig,
                    vadSilenceDurationMs: options.vadSilenceDurationMs
                });
                this.startMicrophone(activeSessionId);
                if (this.callbacks.onOpen) {
                    this.callbacks.onOpen();
                }
            };

            this.ws.onmessage = async (event: MessageEvent) => {
                try {
                    let jsonData: any;
                    if (event.data instanceof Blob) {
                        const text = await event.data.text();
                        jsonData = JSON.parse(text);
                    } else if (typeof event.data === 'string') {
                        jsonData = JSON.parse(event.data);
                    } else {
                        return;
                    }
                    this.handleServerMessage(jsonData);
                } catch (e) {
                    console.error('Error parsing live WS response:', e);
                }
            };

            this.ws.onerror = (err) => {
                console.error('Live WS Error:', err);
                if (this.callbacks.onError) {
                    this.callbacks.onError('WebSocket connection error.');
                }
            };

            this.ws.onclose = (event) => {
                if (this.sessionId !== activeSessionId) return;
                console.log('Live WS Closed:', event.reason);
                this.cleanup();
                this.updateStatus('disconnected');
                if (this.callbacks.onClose) {
                    this.callbacks.onClose(event.reason || 'Closed');
                }
            };

        } catch (e: any) {
            this.cleanup();
            this.updateStatus('disconnected');
            throw e;
        }
    }

    /**
     * Stop and cleanup the active Live Translate session.
     */
    public stop(): void {
        this.cleanup();
        this.updateStatus('disconnected');
    }

    private updateStatus(status: 'disconnected' | 'connecting' | 'connected' | 'listening'): void {
        if (this.callbacks.onStatusChange) {
            this.callbacks.onStatusChange(status);
        }
    }

    private sendSetup(params: {
        model: GeminiLiveModel;
        targetLangCode: string;
        voiceName: string;
        systemInstruction?: string;
        echoTargetLanguage: boolean;
        useTranslationConfig: boolean;
        vadSilenceDurationMs?: number;
    }): void {
        if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return;

        // Map to official Gemini Live Translate BCP-47 language code (e.g. zh-Hant, zh-Hans, en, ja)
        const resolvedTargetLang = resolveLiveTranslateLanguageCode(params.targetLangCode);

        const generationConfig: Record<string, any> = {
            responseModalities: ['AUDIO'],
            speechConfig: {
                voiceConfig: {
                    prebuiltVoiceConfig: {
                        voiceName: params.voiceName
                    }
                }
            }
        };

        if (params.useTranslationConfig) {
            generationConfig.translationConfig = {
                targetLanguageCode: resolvedTargetLang,
                echoTargetLanguage: params.echoTargetLanguage
            };
        }

        const setupPayload: Record<string, any> = {
            model: `models/${params.model}`,
            inputAudioTranscription: {},
            outputAudioTranscription: {},
            generationConfig
        };

        // Configure server-side VAD relaxation when supported (gemini-4-live)
        if (!params.useTranslationConfig && params.vadSilenceDurationMs) {
            setupPayload.realtimeInputConfig = {
                automaticActivityDetection: {
                    disabled: false,
                    endOfSpeechSensitivity: 'END_SENSITIVITY_LOW',
                    silenceDurationMs: params.vadSilenceDurationMs
                }
            };
        }

        if (params.systemInstruction && params.systemInstruction.trim()) {
            setupPayload.systemInstruction = {
                parts: [{ text: params.systemInstruction.trim() }]
            };
        }

        this.ws.send(JSON.stringify({ setup: setupPayload }));
    }

    private async startMicrophone(activeSessionId: number): Promise<void> {
        try {
            // 1. Get media stream
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    channelCount: 1,
                    echoCancellation: true,
                    noiseSuppression: true,
                    autoGainControl: true
                }
            });

            if (this.sessionId !== activeSessionId || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
                stream.getTracks().forEach(track => track.stop());
                return;
            }
            this.micStream = stream;

            // 2. Setup AudioContext at 16000Hz (downsampling on capture natively)
            const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
            const audioCtx = new AudioContextClass({ sampleRate: 16000 });
            this.inputAudioCtx = audioCtx;

            const source = audioCtx.createMediaStreamSource(stream);

            // Batch 2048 samples (~128ms at 16kHz) inside the AudioWorklet to avoid ~125 WS sends/sec
            const workletCode = `
                class AudioProcessor extends AudioWorkletProcessor {
                    constructor() {
                        super();
                        this._buffer = new Float32Array(2048);
                        this._fill = 0;
                    }
                    process(inputs) {
                        const input = inputs[0];
                        const channel = input && input[0];
                        if (!channel || channel.length === 0) return true;
                        let offset = 0;
                        while (offset < channel.length) {
                            const take = Math.min(this._buffer.length - this._fill, channel.length - offset);
                            this._buffer.set(channel.subarray(offset, offset + take), this._fill);
                            this._fill += take;
                            offset += take;
                            if (this._fill === this._buffer.length) {
                                const chunk = this._buffer.slice();
                                this.port.postMessage(chunk.buffer, [chunk.buffer]);
                                this._fill = 0;
                            }
                        }
                        return true;
                    }
                }
                registerProcessor('audio-processor', AudioProcessor);
            `;

            const blob = new Blob([workletCode], { type: 'application/javascript' });
            const workletUrl = URL.createObjectURL(blob);
            this.workletUrl = workletUrl;
            await audioCtx.audioWorklet.addModule(workletUrl);

            if (this.sessionId !== activeSessionId || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
                this.cleanup();
                return;
            }

            this.workletNode = new AudioWorkletNode(audioCtx, 'audio-processor');

            this.workletNode.port.onmessage = (event) => {
                if (this.sessionId !== activeSessionId || !this.ws || this.ws.readyState !== WebSocket.OPEN) return;

                const inputData = event.data instanceof ArrayBuffer ? new Float32Array(event.data) : (event.data as Float32Array);
                const pcmBuffer = this.floatTo16BitPCM(inputData);
                const base64Audio = this.arrayBufferToBase64(pcmBuffer);

                const audioMessage = {
                    realtimeInput: {
                        audio: {
                            mimeType: 'audio/pcm;rate=16000',
                            data: base64Audio
                        }
                    }
                };

                try {
                    this.ws.send(JSON.stringify(audioMessage));
                } catch (err) {
                    console.error('Failed to send audio chunk:', err);
                }
            };

            source.connect(this.workletNode);
            this.workletNode.connect(audioCtx.destination);

            this.updateStatus('listening');

        } catch (err: any) {
            if (this.sessionId !== activeSessionId) return;
            console.error('Microphone error in Live Translate:', err);
            if (this.callbacks.onError) {
                this.callbacks.onError(`Microphone error: ${err.message || err}`);
            }
            this.stop();
        }
    }

    private handleServerMessage(message: any): void {
        if (message.error && this.callbacks.onError) {
            this.callbacks.onError(message.error.message || 'Gemini Live API error');
            return;
        }

        const serverContent = message.serverContent;
        if (!serverContent) return;

        // 1. Process Input Transcription (user spoken speech transcribed to text)
        if (serverContent.inputTranscription && serverContent.inputTranscription.text) {
            const inputText = serverContent.inputTranscription.text;
            if (this.callbacks.onInputTranscription) {
                this.callbacks.onInputTranscription(inputText);
            }
        }

        // 2. Process Output Transcription (translated text from Gemini)
        if (serverContent.outputTranscription && serverContent.outputTranscription.text) {
            const outputText = serverContent.outputTranscription.text;
            if (this.callbacks.onOutputTranscription) {
                this.callbacks.onOutputTranscription(outputText);
            }
        }

        // 3. Process normal modelTurn parts (if any)
        const parts = serverContent.modelTurn?.parts;
        if (parts) {
            for (const part of parts) {
                // Process translated text
                if (part.text && this.callbacks.onText) {
                    this.callbacks.onText(part.text);
                }

                // Process audio chunk (24kHz PCM) when audio playback is enabled
                if (this.enableAudioPlayback && part.inlineData && part.inlineData.data) {
                    const mimeType = part.inlineData.mimeType || '';
                    const rateMatch = mimeType.match(/rate=(\d+)/);
                    if (rateMatch) {
                        this.playbackSampleRate = parseInt(rateMatch[1], 10);
                    }

                    const base64Data = part.inlineData.data;
                    const arrayBuffer = this.base64ToArrayBuffer(base64Data);
                    const float32Data = this.pcmToFloat32(arrayBuffer);
                    
                    this.queueAudioChunk(float32Data);
                }
            }
        }

        // 4. Handle turn completion or interruption
        if (serverContent.turnComplete || serverContent.interrupted) {
            if (this.callbacks.onTurnComplete) {
                this.callbacks.onTurnComplete();
            }
        }
    }

    private queueAudioChunk(chunk: Float32Array): void {
        this.audioQueue.push(chunk);
        
        if (!this.isPlayingAudio) {
            if (!this.outputAudioCtx) {
                const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
                this.outputAudioCtx = new AudioContextClass();
                this.nextPlayTime = this.outputAudioCtx.currentTime;
            }
            this.playNextChunk();
        }
    }

    private playNextChunk(): void {
        if (this.audioQueue.length === 0) {
            this.isPlayingAudio = false;
            if (this.callbacks.onSpeakingChange) {
                this.callbacks.onSpeakingChange(false);
            }
            return;
        }

        this.isPlayingAudio = true;
        if (this.callbacks.onSpeakingChange) {
            this.callbacks.onSpeakingChange(true);
        }

        const chunk = this.audioQueue.shift()!;
        if (!this.outputAudioCtx) return;

        // Create buffer for output (24kHz typically from Gemini)
        const audioBuffer = this.outputAudioCtx.createBuffer(1, chunk.length, this.playbackSampleRate);
        audioBuffer.copyToChannel(chunk as Float32Array<ArrayBuffer>, 0);

        const source = this.outputAudioCtx.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(this.outputAudioCtx.destination);

        const now = this.outputAudioCtx.currentTime;
        if (this.nextPlayTime < now) {
            this.nextPlayTime = now + 0.05; // 50ms buffer time for jitter
        }

        source.start(this.nextPlayTime);
        this.activeSources.push(source);

        this.nextPlayTime += audioBuffer.duration;

        source.onended = () => {
            // Remove source from list of active sources
            this.activeSources = this.activeSources.filter(s => s !== source);
            this.playNextChunk();
        };
    }

    /**
     * Stop currently playing translations
     */
    public stopPlayback(): void {
        for (const source of this.activeSources) {
            try {
                source.stop();
            } catch (e) {
                // Ignore errors
            }
        }
        this.activeSources = [];
        this.audioQueue = [];
        this.isPlayingAudio = false;
        if (this.callbacks.onSpeakingChange) {
            this.callbacks.onSpeakingChange(false);
        }
    }

    private cleanup(): void {
        // Invalidate any in-flight async microphone setup
        this.sessionId++;

        // Stop audio playback
        this.stopPlayback();

        // Close output AudioContext
        if (this.outputAudioCtx) {
            try {
                this.outputAudioCtx.close();
            } catch (e) {}
            this.outputAudioCtx = null;
        }

        // Stop microphone nodes
        if (this.workletNode) {
            try {
                this.workletNode.port.onmessage = null;
                this.workletNode.port.close();
                this.workletNode.disconnect();
            } catch (e) {}
            this.workletNode = null;
        }

        if (this.workletUrl) {
            URL.revokeObjectURL(this.workletUrl);
            this.workletUrl = null;
        }

        if (this.inputAudioCtx) {
            try {
                this.inputAudioCtx.close();
            } catch (e) {}
            this.inputAudioCtx = null;
        }

        if (this.micStream) {
            this.micStream.getTracks().forEach(track => track.stop());
            this.micStream = null;
        }

        // Close WebSocket without triggering stale onclose callbacks
        if (this.ws) {
            try {
                this.ws.onopen = null;
                this.ws.onmessage = null;
                this.ws.onerror = null;
                this.ws.onclose = null;
                this.ws.close();
            } catch (e) {}
            this.ws = null;
        }
    }

    // --- Audio Utilities ---

    private floatTo16BitPCM(float32Array: Float32Array): ArrayBuffer {
        const buffer = new ArrayBuffer(float32Array.length * 2);
        const view = new DataView(buffer);
        for (let i = 0; i < float32Array.length; i++) {
            let s = Math.max(-1, Math.min(1, float32Array[i]));
            view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
        }
        return buffer;
    }

    private arrayBufferToBase64(buffer: ArrayBuffer): string {
        const bytes = new Uint8Array(buffer);
        const chunkSize = 0x8000;
        const parts: string[] = [];
        for (let i = 0; i < bytes.byteLength; i += chunkSize) {
            parts.push(String.fromCharCode(...bytes.subarray(i, i + chunkSize)));
        }
        return window.btoa(parts.join(''));
    }

    private base64ToArrayBuffer(base64: string): ArrayBuffer {
        const binaryString = window.atob(base64);
        const len = binaryString.length;
        const bytes = new Uint8Array(len);
        for (let i = 0; i < len; i++) {
            bytes[i] = binaryString.charCodeAt(i);
        }
        return bytes.buffer;
    }

    private pcmToFloat32(arrayBuffer: ArrayBuffer): Float32Array {
        const int16Array = new Int16Array(arrayBuffer);
        const float32Array = new Float32Array(int16Array.length);
        for (let i = 0; i < int16Array.length; i++) {
            float32Array[i] = int16Array[i] / 32768;
        }
        return float32Array;
    }
}
