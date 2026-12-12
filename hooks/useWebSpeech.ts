import { useState, useRef, useCallback, useEffect, useMemo } from 'react';
import { createVad } from '@fluidinference/fluidvad';
import fluidvadWasmUrl from '@fluidinference/fluidvad/dist/fluidvad_bg.wasm?url';

interface UseWebSpeechOptions {
    onResult: (transcript: string, isFinal: boolean) => void;
    onError: (error: string) => void;
    onStart: () => void;
    onEnd: () => void;
}

// Safely access vendor-prefixed SpeechRecognition
const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

import { normalizeWebSpeechLang, getFallbackWebSpeechLang } from '../utils/speechUtils';

// Module-level cached FluidVAD WASM buffer to avoid re-fetching on every recognition start
let cachedFluidVadWasmPromise: Promise<ArrayBuffer> | null = null;
function getFluidVadWasmBuffer(): Promise<ArrayBuffer> {
    if (!cachedFluidVadWasmPromise) {
        cachedFluidVadWasmPromise = fetch(fluidvadWasmUrl)
            .then(res => res.arrayBuffer())
            .catch(err => {
                cachedFluidVadWasmPromise = null;
                throw err;
            });
    }
    return cachedFluidVadWasmPromise;
}

// Detect mobile environments (Android / iOS) where mic hardware access is strictly exclusive
const isMobileDevice = typeof navigator !== 'undefined' && 
    /Android|iPhone|iPad|iPod|webOS|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent || '');

// Helper to intelligently combine speech segments (respects CJK character boundaries and prevents duplication)
export function combineTranscript(phrases: string[], interim: string): string {
    const parts = phrases.map(p => p.trim()).filter(Boolean);
    const cleanInterim = interim.trim();
    if (cleanInterim) {
        parts.push(cleanInterim);
    }
    if (parts.length === 0) return '';

    const isCjk = (char: string) => /[\p{Unified_Ideograph}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u.test(char);
    let result = parts[0];

    for (let i = 1; i < parts.length; i++) {
        const prev = parts[i - 1];
        const curr = parts[i];
        if (!curr) continue;

        // Skip exact duplicate phrases
        if (curr === prev) {
            continue;
        }

        // If curr already contains prev as a prefix
        if (curr.startsWith(prev) && prev.length >= 3) {
            result = result.slice(0, result.length - prev.length) + curr;
            continue;
        }
        // If prev already ends with curr
        if (prev.endsWith(curr) && curr.length >= 3) {
            continue;
        }

        const lastChar = result.slice(-1);
        const firstChar = curr.slice(0, 1);
        if (isCjk(lastChar) && isCjk(firstChar)) {
            result += curr;
        } else {
            result += ' ' + curr;
        }
    }
    return result.trim();
}

export const useWebSpeech = ({ onResult, onError, onStart, onEnd }: UseWebSpeechOptions) => {
    const [isListening, setIsListening] = useState(false);
    
    // Stable callback refs to eliminate re-render loops and stale closures
    const onResultRef = useRef(onResult);
    const onErrorRef = useRef(onError);
    const onStartRef = useRef(onStart);
    const onEndRef = useRef(onEnd);

    useEffect(() => {
        onResultRef.current = onResult;
        onErrorRef.current = onError;
        onStartRef.current = onStart;
        onEndRef.current = onEnd;
    });

    const recognitionRef = useRef<any | null>(null);
    const shouldRestart = useRef(false);
    const restartTimeoutRef = useRef<NodeJS.Timeout | null>(null);
    const hasTriedFallbackLangRef = useRef(false);

    // Utterance tracking and single-flush guard
    const isFlushedRef = useRef(false);
    const hasSpokenRef = useRef(false);
    const currentTranscriptRef = useRef('');

    // FluidVAD resources
    const audioContextRef = useRef<AudioContext | null>(null);
    const mediaStreamRef = useRef<MediaStream | null>(null);
    const workletNodeRef = useRef<AudioWorkletNode | null>(null);
    const vadInstanceRef = useRef<any | null>(null);
    const vadSessionIdRef = useRef(0);
    const fallbackSilenceTimerRef = useRef<NodeJS.Timeout | null>(null);

    // Stop and teardown FluidVAD audio pipeline
    const stopFluidVad = useCallback(() => {
        vadSessionIdRef.current++;
        if (fallbackSilenceTimerRef.current) {
            clearTimeout(fallbackSilenceTimerRef.current);
            fallbackSilenceTimerRef.current = null;
        }
        if (workletNodeRef.current) {
            try {
                workletNodeRef.current.port.onmessage = null;
                workletNodeRef.current.port.close();
                workletNodeRef.current.disconnect();
            } catch {}
            workletNodeRef.current = null;
        }
        if (vadInstanceRef.current) {
            try {
                vadInstanceRef.current.free?.();
            } catch {}
            vadInstanceRef.current = null;
        }
        if (mediaStreamRef.current) {
            try {
                mediaStreamRef.current.getTracks().forEach(track => track.stop());
            } catch {}
            mediaStreamRef.current = null;
        }
        if (audioContextRef.current) {
            try {
                audioContextRef.current.close();
            } catch {}
            audioContextRef.current = null;
        }
    }, []);

    // Flush accumulated transcript as final and stop recognition
    const flushAsFinal = useCallback(() => {
        if (isFlushedRef.current) return;
        isFlushedRef.current = true;

        if (fallbackSilenceTimerRef.current) {
            clearTimeout(fallbackSilenceTimerRef.current);
            fallbackSilenceTimerRef.current = null;
        }
        if (restartTimeoutRef.current) {
            clearTimeout(restartTimeoutRef.current);
            restartTimeoutRef.current = null;
        }

        shouldRestart.current = false;
        stopFluidVad();

        if (recognitionRef.current) {
            try {
                recognitionRef.current.stop();
            } catch {}
        }

        setIsListening(false);

        const textToEmit = currentTranscriptRef.current.trim();
        if (textToEmit) {
            onResultRef.current(textToEmit, true);
        }
        currentTranscriptRef.current = '';
        hasSpokenRef.current = false;

        onEndRef.current();
    }, [stopFluidVad]);

    // Initialize FluidVAD with mic (only on desktop where concurrent capture is supported by OS)
    const startFluidVad = useCallback(async () => {
        // On mobile devices, microphone hardware cannot be shared concurrently with SpeechRecognition
        if (isMobileDevice) {
            return;
        }

        stopFluidVad();
        const sessionId = ++vadSessionIdRef.current;

        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    channelCount: 1,
                    echoCancellation: true,
                    noiseSuppression: true,
                    autoGainControl: true,
                }
            });
            if (vadSessionIdRef.current !== sessionId || isFlushedRef.current) {
                stream.getTracks().forEach(track => track.stop());
                return;
            }
            mediaStreamRef.current = stream;

            const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
            const audioContext = new AudioCtx({ sampleRate: 16000 });
            audioContextRef.current = audioContext;

            // Ensure worklet is registered
            if (!(globalThis as any).fluidVadWorkletUrl) {
                const workletCode = `
                class FluidVadProcessor extends AudioWorkletProcessor {
                    constructor() {
                        super();
                        this._buffer = new Float32Array(512);
                        this._fill = 0;
                    }
                    process(inputs) {
                        const channel = inputs[0] && inputs[0][0];
                        if (!channel) return true;
                        let offset = 0;
                        while (offset < channel.length) {
                            const take = Math.min(this._buffer.length - this._fill, channel.length - offset);
                            this._buffer.set(channel.subarray(offset, offset + take), this._fill);
                            this._fill += take;
                            offset += take;
                            if (this._fill === this._buffer.length) {
                                const frame = this._buffer.slice();
                                this.port.postMessage(frame.buffer, [frame.buffer]);
                                this._fill = 0;
                            }
                        }
                        return true;
                    }
                }
                registerProcessor("fluidvad-processor", FluidVadProcessor);
                `;
                const blob = new Blob([workletCode], { type: 'application/javascript' });
                (globalThis as any).fluidVadWorkletUrl = URL.createObjectURL(blob);
            }

            await audioContext.audioWorklet.addModule((globalThis as any).fluidVadWorkletUrl);
            if (vadSessionIdRef.current !== sessionId || isFlushedRef.current) {
                stopFluidVad();
                return;
            }

            const wasmBuffer = await getFluidVadWasmBuffer();
            if (vadSessionIdRef.current !== sessionId || isFlushedRef.current) {
                stopFluidVad();
                return;
            }

            // Configure VAD: 1.5s silence duration gives plenty of breathing room across pauses
            const vad = await createVad(
                { threshold: 0.5, minSilenceDuration: 1.5, maxSpeechDuration: 30, speechPadding: 0.3 },
                { wasm: wasmBuffer.slice(0) }
            );
            if (vadSessionIdRef.current !== sessionId || isFlushedRef.current) {
                try { (vad as any).free?.(); } catch {}
                stopFluidVad();
                return;
            }
            vadInstanceRef.current = vad;

            const source = audioContext.createMediaStreamSource(stream);
            const processor = new AudioWorkletNode(audioContext, "fluidvad-processor");
            workletNodeRef.current = processor;

            processor.port.onmessage = (e) => {
                if (vadSessionIdRef.current !== sessionId) return;
                const samples = new Float32Array(e.data);
                const events = vad.push(samples);

                for (const event of events) {
                    if (event.isStart) {
                        // User started speaking: cancel any pending silence fallback
                        if (fallbackSilenceTimerRef.current) {
                            clearTimeout(fallbackSilenceTimerRef.current);
                            fallbackSilenceTimerRef.current = null;
                        }
                    } else {
                        // Silence exceeded minSilenceDuration: utterance is genuinely finished!
                        flushAsFinal();
                    }
                }
            };

            source.connect(processor);
            processor.connect(audioContext.destination);
        } catch (err) {
            console.warn('[FluidVAD] Could not initialize FluidVAD on mic stream, using fallback silence detector:', err);
            stopFluidVad();
        }
    }, [stopFluidVad, flushAsFinal]);

    // Schedule fallback timer in case FluidVAD is unavailable or un-triggered
    const scheduleFallbackSilence = useCallback(() => {
        if (fallbackSilenceTimerRef.current) {
            clearTimeout(fallbackSilenceTimerRef.current);
        }
        // 1.5s silence window before auto-committing
        fallbackSilenceTimerRef.current = setTimeout(() => {
            flushAsFinal();
        }, 1500);
    }, [flushAsFinal]);

    // Setup SpeechRecognition once
    useEffect(() => {
        if (!SpeechRecognition) {
            console.warn("Web Speech API is not supported by this browser.");
            return;
        }

        const recognition = new SpeechRecognition();
        recognition.continuous = true; // Keep listening across multiple pauses
        recognition.interimResults = true; // Emit interim results

        recognition.onstart = () => {
            if (restartTimeoutRef.current) {
                clearTimeout(restartTimeoutRef.current);
                restartTimeoutRef.current = null;
            }
            setIsListening(true);
            onStartRef.current();
        };

        recognition.onend = () => {
            if (restartTimeoutRef.current) {
                clearTimeout(restartTimeoutRef.current);
                restartTimeoutRef.current = null;
            }

            if (isFlushedRef.current) {
                return;
            }

            // If user has spoken something and onend fired, this utterance has finished!
            if (hasSpokenRef.current && currentTranscriptRef.current.trim()) {
                flushAsFinal();
                return;
            }

            // If user hasn't spoken anything yet, allow restart to stay listening
            if (shouldRestart.current && !hasSpokenRef.current) {
                restartTimeoutRef.current = setTimeout(() => {
                    if (shouldRestart.current && !hasSpokenRef.current && recognitionRef.current) {
                        try {
                            recognitionRef.current.start();
                        } catch (e) {
                            console.warn('[WebSpeech] Recognition restart error:', e);
                            setIsListening(false);
                            flushAsFinal();
                            stopFluidVad();
                            onEndRef.current();
                        }
                    }
                }, 80);
            } else {
                setIsListening(false);
                flushAsFinal();
                stopFluidVad();
                onEndRef.current();
            }
        };

        recognition.onerror = (event: any) => {
            console.warn('[WebSpeech] Recognition error:', event.error);

            // 'no-speech' is common on pauses, ignore it so recognition can keep listening
            if (event.error === 'no-speech' || event.error === 'aborted') {
                return;
            }

            // If audio capture conflict occurs, immediately release FluidVAD's mic stream
            if (event.error === 'audio-capture') {
                stopFluidVad();
            }

            // Language not supported on this specific mobile engine: try graceful fallback
            if (event.error === 'language-not-supported' && !hasTriedFallbackLangRef.current) {
                hasTriedFallbackLangRef.current = true;
                const currentLang = recognitionRef.current?.lang || '';
                const fallback = getFallbackWebSpeechLang(currentLang);

                if (fallback && fallback !== currentLang && recognitionRef.current) {
                    console.warn(`[WebSpeech] Fallback from ${currentLang} to ${fallback}`);
                    recognitionRef.current.lang = fallback;
                    try {
                        recognitionRef.current.start();
                        return;
                    } catch {}
                }
            }

            shouldRestart.current = false;
            onErrorRef.current(event.error);
            flushAsFinal();
            stopFluidVad();
        };

        recognition.onresult = (event: any) => {
            const finalParts: string[] = [];
            let sessionInterim = '';

            // Read directly from event.results to avoid accumulating duplicates across events
            for (let i = 0; i < event.results.length; ++i) {
                const res = event.results[i];
                if (!res || !res[0]) continue;
                const transcript = (res[0].transcript || '').trim();
                if (!transcript) continue;

                if (res.isFinal) {
                    const last = finalParts[finalParts.length - 1];
                    if (last) {
                        if (last === transcript) continue;
                        if (transcript.startsWith(last)) {
                            finalParts[finalParts.length - 1] = transcript;
                            continue;
                        }
                        if (last.endsWith(transcript)) continue;
                    }
                    finalParts.push(transcript);
                } else {
                    sessionInterim += (sessionInterim ? ' ' : '') + res[0].transcript;
                }
            }

            // Strip interim text if it duplicates or contains already finalized text
            let cleanInterim = sessionInterim.trim();
            const joinedFinal = combineTranscript(finalParts, '');
            if (joinedFinal && cleanInterim) {
                if (cleanInterim === joinedFinal) {
                    cleanInterim = '';
                } else if (cleanInterim.startsWith(joinedFinal)) {
                    cleanInterim = cleanInterim.slice(joinedFinal.length).trim();
                }
            }

            const fullTranscript = combineTranscript(finalParts, cleanInterim);

            if (fullTranscript) {
                hasSpokenRef.current = true;
                currentTranscriptRef.current = fullTranscript;
                // Emit as interim (isFinal: false) so the UI stays up-to-date
                onResultRef.current(fullTranscript, false);
                scheduleFallbackSilence();
            }
        };

        recognitionRef.current = recognition;

        return () => {
            shouldRestart.current = false;
            isFlushedRef.current = true;
            if (restartTimeoutRef.current) {
                clearTimeout(restartTimeoutRef.current);
                restartTimeoutRef.current = null;
            }
            recognition.onstart = null;
            recognition.onend = null;
            recognition.onerror = null;
            recognition.onresult = null;
            try {
                recognition.stop();
            } catch {}
            stopFluidVad();
        };
    }, [flushAsFinal, stopFluidVad, scheduleFallbackSilence]);

    const startRecognition = useCallback((lang: string) => {
        if (recognitionRef.current && !isListening) {
            try {
                isFlushedRef.current = false;
                hasSpokenRef.current = false;
                currentTranscriptRef.current = '';
                hasTriedFallbackLangRef.current = false;
                const normalizedLang = normalizeWebSpeechLang(lang);
                recognitionRef.current.lang = normalizedLang;
                shouldRestart.current = true;
                recognitionRef.current.start();
                startFluidVad();
            } catch (e) {
                console.error("Could not start speech recognition:", e);
                onErrorRef.current("Failed to start recognition.");
            }
        }
    }, [isListening, startFluidVad]);

    const stopRecognition = useCallback(() => {
        shouldRestart.current = false;
        if (restartTimeoutRef.current) {
            clearTimeout(restartTimeoutRef.current);
            restartTimeoutRef.current = null;
        }
        flushAsFinal();
        stopFluidVad();
        if (recognitionRef.current && isListening) {
            try {
                recognitionRef.current.stop();
            } catch {}
        }
        setIsListening(false);
    }, [isListening, flushAsFinal, stopFluidVad]);

    return useMemo(() => ({
        isListening,
        startRecognition,
        stopRecognition
    }), [isListening, startRecognition, stopRecognition]);
};
