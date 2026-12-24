
import React, { useState, useCallback, useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import TranslationInput from './components/TranslationInput';
import TranslationOutput from './components/TranslationOutput';
import CameraView from './components/CameraView';
import SettingsModal from './components/SettingsModal';
import HistoryModal from './components/HistoryModal';
import ExpandedTextModal from './components/ExpandedTextModal';
import LensOverlayModal from './components/LensOverlayModal';
import ConversationModal from './components/ConversationModal';
import PwaUpdatePrompt from './components/PwaUpdatePrompt';
import { translateTextStream as translateTextGeminiStream, translateImage as translateImageGemini, translateImageWithLens as translateImageWithLensGemini, transcribeAudioGemini } from './services/geminiService';
import { translateTextStream as translateTextOpenAIStream, translateImage as translateImageOpenAI, translateImageWithLens as translateImageWithLensOpenAI, transcribeAudioOpenAI } from './services/openaiService';
import { downloadManager, type DownloadProgress } from './services/downloadManager';
import { processAudioForTranscription, checkAsrModelCacheStatus, clearAsrCache } from './services/asrService';
import { useWebSpeech } from './hooks/useWebSpeech';
import { usePaddleOcr } from './hooks/usePaddleOcr';
import { deleteOcrModelCache } from './utils/db';
import { filterVoicesForLanguage, normalizeWebSpeechLang, getLanguagePromptDescription } from './utils/speechUtils';
import { convertOcrToLensBlocks, processOcrResult } from './utils/ocrLensUtils';
import { translateOfflineLensBlocks } from './services/offlineLensService';
import type { Language, TranslationHistoryItem, AsrEngineType, NemotronProfile, NemotronBeamWidth, ImageLensResult } from './types';
import { LANGUAGES, OFFLINE_MODELS, OFFLINE_MODELS_TS, ASR_MODELS, OCR_MODELS } from './constants';
import { GeminiLiveService } from './services/geminiLiveService';

interface CustomMediaRecorder {
    state: 'recording' | 'inactive';
    stop: () => void;
    mimeType: string;
}

const safeJsonParse = <T,>(raw: string | null, fallback: T): T => {
    if (raw === null) return fallback;
    try {
        return JSON.parse(raw) as T;
    } catch {
        return fallback;
    }
};

// Direct in-memory encoder from 16kHz mono Float32Array to WAV Blob (zero AudioContext overhead)
const float32SamplesToWavBlob = (monoChannel: Float32Array, sampleRate: number = 16000): Blob => {
    const numOfChan = 1;
    const length = monoChannel.length * numOfChan * 2 + 44;
    const bufferArray = new ArrayBuffer(length);
    const view = new DataView(bufferArray);
    let pos = 0;

    const setUint16 = (data: number) => {
        view.setUint16(pos, data, true);
        pos += 2;
    };
    const setUint32 = (data: number) => {
        view.setUint32(pos, data, true);
        pos += 4;
    };
    const setString = (str: string) => {
        for (let i = 0; i < str.length; i++) {
            view.setUint8(pos + i, str.charCodeAt(i));
        }
        pos += str.length;
    };

    setString('RIFF');
    setUint32(length - 8);
    setString('WAVE');
    setString('fmt ');
    setUint32(16);
    setUint16(1);
    setUint16(numOfChan);
    setUint32(sampleRate);
    setUint32(sampleRate * 2 * numOfChan);
    setUint16(numOfChan * 2);
    setUint16(16);
    setString('data');
    setUint32(monoChannel.length * 2);

    for (let i = 0; i < monoChannel.length; i++) {
        const sample = Math.max(-1, Math.min(1, monoChannel[i]));
        view.setInt16(pos, sample < 0 ? sample * 0x8000 : sample * 0x7FFF, true);
        pos += 2;
    }

    return new Blob([view], { type: 'audio/wav' });
};


interface AppMessage {
    type: 'log' | 'transcription' | 'transcription-partial' | 'loaded' | 'error' | 'progress' | 'unloaded';
    payload: any;
}

const App: React.FC = () => {
    const { t, i18n } = useTranslation();
    const [inputText, setInputText] = useState('');
    const [translatedText, setTranslatedText] = useState('');
    const [sourceLang, setSourceLang] = useState<Language>(() => {
        const saved = localStorage.getItem('source-lang');
        if (saved) {
            const lang = LANGUAGES.find(l => l.code === saved);
            if (lang) return lang;
        }
        return LANGUAGES[0];
    });
    const [targetLang, setTargetLang] = useState<Language>(() => {
        const saved = localStorage.getItem('target-lang');
        if (saved) {
            const lang = LANGUAGES.find(l => l.code === saved);
            if (lang) return lang;
        }
        return LANGUAGES[6];
    });

    const sourceLangRef = useRef<Language>(sourceLang);
    const targetLangRef = useRef<Language>(targetLang);

    useEffect(() => {
        sourceLangRef.current = sourceLang;
    }, [sourceLang]);

    useEffect(() => {
        targetLangRef.current = targetLang;
    }, [targetLang]);

    const [isLoading, setIsLoading] = useState(false);
    const [isTranscribing, setIsTranscribing] = useState(false);
    
    const [isRecording, setIsRecording] = useState(false);
    const [isAstRecording, setIsAstRecording] = useState(false);
    const [isCameraOpen, setIsCameraOpen] = useState(false);
    
    const [isSettingsOpen, setIsSettingsOpen] = useState(false);
    const [isHistoryOpen, setIsHistoryOpen] = useState(false);
    const [isExpandedTextOpen, setIsExpandedTextOpen] = useState(false);
    const [isConversationOpen, setIsConversationOpen] = useState(false);
    const [isLensModalOpen, setIsLensModalOpen] = useState(false);
    const [isLensLoading, setIsLensLoading] = useState(false);
    const [lensResult, setLensResult] = useState<ImageLensResult | null>(null);
    const [history, setHistory] = useState<TranslationHistoryItem[]>([]);
    
    // Shared settings
    const [apiKey, setApiKey] = useState('');
    const [modelName, setModelName] = useState('gemini-3.5-flash-lite');

    // Online provider settings
    const [onlineProvider, setOnlineProvider] = useState('gemini');
    const [openaiApiUrl, setOpenaiApiUrl] = useState('');
    
    // Offline settings
    const [huggingFaceApiKey, setHuggingFaceApiKey] = useState('');
    const [offlineModelName, setOfflineModelName] = useState('');
    const [isTwoStepJpCn, setIsTwoStepJpCn] = useState(false);
    
    const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
    const [isOnline, setIsOnline] = useState(navigator.onLine);
    const [isSpeaking, setIsSpeaking] = useState(false);
    const [speakingGender, setSpeakingGender] = useState<'female' | 'male' | null>(null);

    // Offline TTS settings
    const [isOfflineTtsEnabled, setIsOfflineTtsEnabled] = useState(false);
    const [offlineTtsVoiceURI, setOfflineTtsVoiceURI] = useState('');
    const [offlineTtsRate, setOfflineTtsRate] = useState(1);
    const [offlineTtsPitch, setOfflineTtsPitch] = useState(1);

    const [isOfflineModeEnabled, setIsOfflineModeEnabled] = useState(false);
    const [downloadProgress, setDownloadProgress] = useState<Record<string, DownloadProgress>>({});
    const [isOfflineModelInitializing, setIsOfflineModelInitializing] = useState(false);
    const [isOfflineModelInitialized, setIsOfflineModelInitialized] = useState(false);

    // Offline Model Parameters
    const [offlineMaxTokens, setOfflineMaxTokens] = useState(2048);
    const [offlineTopK, setOfflineTopK] = useState(40);
    const [offlineTemperature, setOfflineTemperature] = useState(0.3);
    const [offlineRandomSeed, setOfflineRandomSeed] = useState(1);
    const [offlineSupportAudio, setOfflineSupportAudio] = useState(false);
    const [offlineAudioRealtime, setOfflineAudioRealtime] = useState(false);
    const [offlineMaxNumImages, setOfflineMaxNumImages] = useState(0);

    // ASR State
    const [isWebSpeechApiEnabled, setIsWebSpeechApiEnabled] = useState<boolean>(() => {
        try {
            const saved = localStorage.getItem('is-web-speech-api-enabled');
            return saved !== null ? JSON.parse(saved) : true;
        } catch {
            return true;
        }
    });
    const [isOfflineAsrEnabled, setIsOfflineAsrEnabled] = useState<boolean>(() => {
        try {
            const saved = localStorage.getItem('is-offline-asr-enabled');
            return saved !== null ? JSON.parse(saved) : false;
        } catch {
            return false;
        }
    });
    const [isRealtimeAsrEnabled, setIsRealtimeAsrEnabled] = useState<boolean>(() => {
        try {
            const saved = localStorage.getItem('is-realtime-asr-enabled');
            return saved !== null ? JSON.parse(saved) : false;
        } catch {
            return false;
        }
    });
    const [asrModelId, setAsrModelId] = useState<string>(() => {
        const savedEngine = localStorage.getItem('asr-engine');
        if (savedEngine === 'nemotron') return 'nemotron';
        if (savedEngine === 'qwen3') return 'qwen3';
        return localStorage.getItem('asr-model-id') || ASR_MODELS[0].id;
    });
    const [asrEngine, setAsrEngine] = useState<AsrEngineType>(() => {
        const saved = localStorage.getItem('asr-engine');
        if (saved === 'nemotron' || saved === 'qwen3' || saved === 'whisper') {
            return saved as AsrEngineType;
        }
        return 'whisper';
    });
    const [asrProfile, setAsrProfile] = useState<NemotronProfile>(() => {
        const saved = localStorage.getItem('asr-profile');
        if (saved === 'TURBO' || saved === 'FAST' || saved === 'BALANCED' || saved === 'NORMAL' || saved === 'HIGH') {
            return saved as NemotronProfile;
        }
        return 'NORMAL';
    });
    const [asrBeamWidth, setAsrBeamWidth] = useState<NemotronBeamWidth>(() => {
        try {
            const saved = localStorage.getItem('asr-beam-width');
            return saved !== null ? (JSON.parse(saved) as NemotronBeamWidth) : 1;
        } catch {
            return 1;
        }
    });
    const [isAsrInitializing, setIsAsrInitializing] = useState(false);
    const [isAsrInitialized, setIsAsrInitialized] = useState(false);
    const [asrModelsCacheStatus, setAsrModelsCacheStatus] = useState<Record<string, boolean>>({});
    const [asrLoadingProgress, setAsrLoadingProgress] = useState({ file: '', progress: 0 });
    const [isNoiseCancellationEnabled, setIsNoiseCancellationEnabled] = useState<boolean>(() => {
        try {
            const saved = localStorage.getItem('is-noise-cancellation-enabled');
            return saved !== null ? JSON.parse(saved) : true;
        } catch {
            return true;
        }
    });
    const [audioGainValue, setAudioGainValue] = useState<number>(() => {
        try {
            const saved = localStorage.getItem('audio-gain-value');
            return saved !== null ? JSON.parse(saved) : 1.0;
        } catch {
            return 1.0;
        }
    });

    // Offline recording countdown state
    const [recordingCountdown, setRecordingCountdown] = useState<number | null>(null);
    const [isAwaitingAstTranslation, setIsAwaitingAstTranslation] = useState(false);

    // OCR State
    const { status: ocrEngineStatus, error: ocrEngineError, recognize, initializeOcr } = usePaddleOcr();
    const [selectedOcrModel, setSelectedOcrModel] = useState<keyof typeof OCR_MODELS>('PP_v6_small');
    const [isOcrAutoInitEnabled, setIsOcrAutoInitEnabled] = useState(false);

    // Sequential Loading Queue
    const [loadingQueue, setLoadingQueue] = useState<string[]>([]);


    type NotificationType = 'error' | 'success' | 'info';
    interface Notification {
        message: string;
        type: NotificationType;
    }
    const [notification, setNotification] = useState<Notification | null>(null);
    const notificationTimerRef = useRef<number | null>(null);

    // MediaPipe Worker (Offline LLM)
    const workerRef = useRef<Worker | null>(null);
    const messageHandlerRef = useRef((event: MessageEvent) => {});

    // Whisper Worker (Offline ASR)
    const asrWorkerRef = useRef<Worker | null>(null);

    const showNotification = useCallback((message: string, type: NotificationType = 'error') => {
        if (notificationTimerRef.current) {
            clearTimeout(notificationTimerRef.current);
        }
        setNotification({ message, type });
        notificationTimerRef.current = window.setTimeout(() => {
            setNotification(null);
            notificationTimerRef.current = null;
        }, 5000);
    }, []);

    useEffect(() => {
        return () => {
            if (notificationTimerRef.current) {
                clearTimeout(notificationTimerRef.current);
                notificationTimerRef.current = null;
            }
            if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
                mediaRecorderRef.current.stop();
            }
            if (audioAbortControllerRef.current) {
                audioAbortControllerRef.current.abort();
                audioAbortControllerRef.current = null;
            }
            if (translationAbortControllerRef.current) {
                translationAbortControllerRef.current.abort();
                translationAbortControllerRef.current = null;
            }
        };
    }, []);

    const mediaRecorderRef = useRef<CustomMediaRecorder | null>(null);
    const lastProcessedSampleIndexRef = useRef<number>(0);
    
    // Countdown timer
    const countdownTimerRef = useRef<number | null>(null);
    // Translation abort controller
    const translationAbortControllerRef = useRef<AbortController | null>(null);
    // Audio abort controller
    const audioAbortControllerRef = useRef<AbortController | null>(null);
    const onStopRecordingCallbackRef = useRef<((blob: Blob, rawSamples?: Float32Array) => void) | null>(null);
    // Flag to handle reverse translation logic after ASR
    const isReverseTranslateRef = useRef(false);
    const isAsrProcessingRef = useRef(false);
    const vadWorkerRef = useRef<Worker | null>(null);

    const setAsrBusy = useCallback((busy: boolean) => {
        isAsrProcessingRef.current = busy;
        vadWorkerRef.current?.postMessage({ type: 'set-busy', payload: busy });
    }, []);

    useEffect(() => {
        const isMobileDevice = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
        const worker = new Worker(new URL('./workers/vad.worker.ts', import.meta.url), {
            type: 'module',
        });
        worker.onerror = (err) => {
            console.error('VAD Worker error:', err);
        };
        vadWorkerRef.current = worker;
        worker.postMessage({ type: 'warmup', payload: { isMobileDevice } });
        return () => {
            worker.onmessage = null;
            worker.onerror = null;
            worker.terminate();
            vadWorkerRef.current = null;
        };
    }, []);

    // Gemini 4 Live Service Ref
    const liveServiceRef = useRef<GeminiLiveService | null>(null);

    // Refs for streaming text accumulation in Gemini 4 Live Translate
    const accumulatedInputRef = useRef('');
    const accumulatedTranslatedRef = useRef('');
    const currentActiveInputRef = useRef('');
    const currentActiveTranslatedRef = useRef('');

    useEffect(() => {
        liveServiceRef.current = new GeminiLiveService({
            onOpen: () => {
                console.log("Live Translate Session Opened");
            },
            onClose: (reason) => {
                console.log("Live Translate Session Closed:", reason);
				// Commit any remaining active transcripts before ending
                if (currentActiveInputRef.current) {
                    accumulatedInputRef.current = accumulatedInputRef.current + currentActiveInputRef.current;
                    currentActiveInputRef.current = '';
                }
                if (currentActiveTranslatedRef.current) {
                    accumulatedTranslatedRef.current = accumulatedTranslatedRef.current  + currentActiveTranslatedRef.current;
                    currentActiveTranslatedRef.current = '';
                }

                // Save to translation history if we have any dynamic final output
                const finalIn = accumulatedInputRef.current;
                const finalOut = accumulatedTranslatedRef.current;
                if (finalIn.trim() || finalOut.trim()) {
                    const newHistoryItem: TranslationHistoryItem = {
                        id: Date.now(),
                        inputText: finalIn,
                        translatedText: finalOut,
                        sourceLang: isReverseTranslateRef.current ? targetLangRef.current : sourceLangRef.current,
                        targetLang: isReverseTranslateRef.current ? sourceLangRef.current : targetLangRef.current,
                    };
                    setHistory(prevHistory => {
                        const isDuplicate = prevHistory.length > 0 && 
                            prevHistory[0].inputText === finalIn && 
                            prevHistory[0].translatedText === finalOut;
                        if (isDuplicate) return prevHistory;

                        const updatedHistory = [newHistoryItem, ...prevHistory].slice(0, 50);
                        localStorage.setItem('translation-history', JSON.stringify(updatedHistory));
                        return updatedHistory;
                    });
                }

                setIsRecording(false);
                setIsAstRecording(false);
                isReverseTranslateRef.current = false;
            },
            onError: (err) => {
                showNotification(err, 'error');
                setIsRecording(false);
                setIsAstRecording(false);
                isReverseTranslateRef.current = false;
            },
            onText: (text) => {
                // If modelTurn text chunk is received, append it to current active translation,
                // but only if we haven't already got a longer outputTranscription (to avoid conflicts)
                if (text && text.length > 0) {
                    if (currentActiveTranslatedRef.current.length < text.length) {
                        currentActiveTranslatedRef.current += text;
                    }
                    const displayInput = accumulatedInputRef.current + currentActiveInputRef.current;
                    const displayTranslated = accumulatedTranslatedRef.current + currentActiveTranslatedRef.current;
                    setInputText(displayInput);
                    setTranslatedText(displayTranslated);
                }
            },
			onInputTranscription: (text) => {
                const lastText = currentActiveInputRef.current;
                if (lastText && text !== lastText) {
                    const normalizedLast = lastText.trim().toLowerCase();
                    const normalizedNew = text.trim().toLowerCase();
                    
                    // Detect if a brand new segment has started
                    const isContinuation = normalizedNew.startsWith(normalizedLast) || 
                                          (normalizedLast.length > 3 && normalizedNew.startsWith(normalizedLast.slice(0, Math.min(normalizedLast.length, 8))));
                    
                    if (!isContinuation) {
                        // Commit the completed segment!
                        accumulatedInputRef.current = accumulatedInputRef.current + lastText;
                        accumulatedTranslatedRef.current = accumulatedTranslatedRef.current + currentActiveTranslatedRef.current;
                        currentActiveTranslatedRef.current = '';
                    }
                }
                currentActiveInputRef.current = text;

                const displayInput = accumulatedInputRef.current + text;
                const displayTranslated = accumulatedTranslatedRef.current + currentActiveTranslatedRef.current;
                
                setInputText(displayInput);
                setTranslatedText(displayTranslated);
            },
            onOutputTranscription: (text) => {
                // Since onOutputTranscription is absolute / growing for the current turn, update it directly
                currentActiveTranslatedRef.current = text;

                const displayInput = accumulatedInputRef.current + currentActiveInputRef.current;
                const displayTranslated = accumulatedTranslatedRef.current + text;

                setInputText(displayInput);
                setTranslatedText(displayTranslated);
            },
            onSpeakingChange: (isLiveSpeaking) => {
                setIsSpeaking(isLiveSpeaking);
                setSpeakingGender(isLiveSpeaking ? 'female' : null);
            }
        });

        return () => {
            if (liveServiceRef.current) {
                liveServiceRef.current.stop();
            }
        };
    }, [showNotification]);

    // --- MediaPipe Worker Logic (Offline LLM) ---
    const getOrCreateWorker = useCallback(() => {
        if (workerRef.current) {
            return workerRef.current;
        }
        const worker = new Worker(new URL('./workers/offline.worker.ts', import.meta.url), { type: 'module' });
        workerRef.current = worker;
    
        const onMessage = (event: MessageEvent) => messageHandlerRef.current(event);
        worker.addEventListener('message', onMessage);
    
        worker.onerror = (error) => {
            console.error('Worker error:', error);
            showNotification(`A critical worker error occurred: ${error.message}`, 'error');
            setIsOfflineModelInitializing(false);
            setIsLoading(false);
        };
        return worker;
    }, [showNotification]);

    useEffect(() => {
        return () => {
            if (workerRef.current) {
                workerRef.current.terminate();
                workerRef.current = null;
            }
        };
    }, []);

    const isTSModelSelected = OFFLINE_MODELS_TS.some(m => m.value === offlineModelName);
    const isModelDownloaded = isOfflineModeEnabled && !!offlineModelName && (isTSModelSelected || downloadProgress[offlineModelName]?.status === 'completed');
    const isOfflineModelReady = isModelDownloaded && isOfflineModelInitialized;
    const isGeminiLiveModel = onlineProvider === 'gemini' && !isOfflineModeEnabled;
    const textModelName = (modelName === 'gemini-3.5-live-translate-preview' || modelName === 'gemini-4-live-translate') ? 'gemini-3.5-flash-lite' : modelName;

    const performTranslate = useCallback(async (textToTranslate: string) => {
        if (!textToTranslate.trim()) {
            setTranslatedText('');
            return;
        }
    
        if (translationAbortControllerRef.current) {
            translationAbortControllerRef.current.abort();
        }
        const controller = new AbortController();
        translationAbortControllerRef.current = controller;
    
        setIsLoading(true);
        setTranslatedText('');
    
        try {
            const sourceLangEn = sourceLang.code === 'auto' ? 'Auto Detect' : sourceLang.code;
            const targetLangEn = targetLang.code;

            if (isOfflineModeEnabled) {
                if (!offlineModelName) throw new Error('Please select an offline model in settings.');
                if (isOfflineModelInitializing) throw new Error('Offline model is still initializing.');
                if (!isOfflineModelReady) throw new Error('Selected offline model is not ready.');
                
                const worker = getOrCreateWorker();
                worker.postMessage({
                    type: 'translate',
                    payload: {
                        text: textToTranslate,
                        sourceLang: sourceLangEn,
                        targetLang: targetLangEn,
                        sourceLangCode: sourceLang.code,
                        targetLangCode: targetLang.code,
                        isTwoStepEnabled: isTwoStepJpCn,
                    }
                });
            } else { // Online mode
                if (!isOnline) throw new Error("You are offline. Enable offline mode or connect to the internet.");
    
                let finalResult = '';
                const onChunk = (chunk: string) => {
                    finalResult += chunk;
                    setTranslatedText(prev => prev.length === 0 ? chunk.trimStart() : prev + chunk);
                };
                if (onlineProvider === 'openai') {
                    if (!apiKey) throw new Error("OpenAI API Key is not set. Please add it in the settings.");
                    if (!openaiApiUrl) throw new Error("OpenAI API URL is not set. Please add it in the settings.");
                    finalResult = await translateTextOpenAIStream(textToTranslate, sourceLangEn, targetLangEn, apiKey, textModelName, openaiApiUrl, onChunk, controller.signal);
                } else { // Gemini is default
                    if (!apiKey) throw new Error("Gemini API Key is not set. Please add it in the settings.");
                    finalResult = await translateTextGeminiStream(textToTranslate, sourceLangEn, targetLangEn, apiKey, textModelName, onChunk, controller.signal);
                }
    
                const newHistoryItem: TranslationHistoryItem = {
                    id: Date.now(), inputText: textToTranslate, translatedText: finalResult, sourceLang, targetLang,
                };
                setHistory(prevHistory => {
                    const updatedHistory = [newHistoryItem, ...prevHistory].slice(0, 50);
                    localStorage.setItem('translation-history', JSON.stringify(updatedHistory));
                    return updatedHistory;
                });
                setIsLoading(false);
            }
    
        } catch (err) {
            if (err instanceof DOMException && err.name === 'AbortError') {
                setIsLoading(false);
                return;
            }
            const errorMessage = err instanceof Error ? err.message : 'An unknown error occurred.';
            showNotification(t('notifications.translationFailed', { errorMessage }), 'error');
            if (err instanceof Error && (err.message.includes('select an offline model') || err.message.includes('API Key is not set') || err.message.includes('API URL is not set'))) {
                setIsSettingsOpen(true);
            }
            console.error(err);
            setIsLoading(false);
        } finally {
            if (!isOfflineModeEnabled && translationAbortControllerRef.current === controller) {
                translationAbortControllerRef.current = null;
            }
        }
    }, [sourceLang, targetLang, apiKey, modelName, textModelName, isOnline, isOfflineModeEnabled, offlineModelName, isOfflineModelReady, isOfflineModelInitializing, showNotification, onlineProvider, openaiApiUrl, isTwoStepJpCn, t, i18n, getOrCreateWorker]);

    const performReverseTranslate = useCallback(async (textToTranslate: string) => {
        if (!textToTranslate.trim()) {
            setInputText('');
            return;
        }

        if (translationAbortControllerRef.current) {
            translationAbortControllerRef.current.abort();
        }
        const controller = new AbortController();
        translationAbortControllerRef.current = controller;

        setIsLoading(true);
        setTranslatedText('');

        try {
            // SWAPPED LANGUAGES for reverse translation
            const sourceLangEn = targetLang.code;
            const targetLangEn = sourceLang.code;

            if (isOfflineModeEnabled) {
                if (!offlineModelName) throw new Error('Please select an offline model in settings.');
                if (isOfflineModelInitializing) throw new Error('Offline model is still initializing.');
                if (!isOfflineModelReady) throw new Error('Selected offline model is not ready.');
                
                const worker = getOrCreateWorker();
                worker.postMessage({
                    type: 'translate',
                    payload: {
                        text: textToTranslate,
                        sourceLang: sourceLangEn,
                        targetLang: targetLangEn,
                        sourceLangCode: targetLang.code, // SWAPPED
                        targetLangCode: sourceLang.code, // SWAPPED
                        isTwoStepEnabled: isTwoStepJpCn,
                    }
                });
            } else { // Online mode
                if (!isOnline) throw new Error("You are offline. Enable offline mode or connect to the internet.");

                let finalResult = '';
                const onChunk = (chunk: string) => {
                    finalResult += chunk;
                    setTranslatedText(prev => prev.length === 0 ? chunk.trimStart() : prev + chunk);
                };
                if (onlineProvider === 'openai') {
                    if (!apiKey) throw new Error("OpenAI API Key is not set.");
                    if (!openaiApiUrl) throw new Error("OpenAI API URL is not set.");
                    finalResult = await translateTextOpenAIStream(textToTranslate, sourceLangEn, targetLangEn, apiKey, textModelName, openaiApiUrl, onChunk, controller.signal);
                } else {
                    if (!apiKey) throw new Error("Gemini API Key is not set.");
                    finalResult = await translateTextGeminiStream(textToTranslate, sourceLangEn, targetLangEn, apiKey, textModelName, onChunk, controller.signal);
                }

                const newHistoryItem: TranslationHistoryItem = {
                    id: Date.now(), inputText: textToTranslate, translatedText: finalResult, sourceLang: targetLang, targetLang: sourceLang, // SWAPPED
                };
                setHistory(prevHistory => {
                    const updatedHistory = [newHistoryItem, ...prevHistory].slice(0, 50);
                    localStorage.setItem('translation-history', JSON.stringify(updatedHistory));
                    return updatedHistory;
                });
                setIsLoading(false);
            }
        } catch (err) {
            if (err instanceof DOMException && err.name === 'AbortError') {
                setIsLoading(false);
                return;
            }
            const errorMessage = err instanceof Error ? err.message : 'An unknown error occurred.';
            showNotification(t('notifications.translationFailed', { errorMessage }), 'error');
            console.error(err);
            setIsLoading(false);
        } finally {
            if (!isOfflineModeEnabled && translationAbortControllerRef.current === controller) {
                translationAbortControllerRef.current = null;
            }
        }
    }, [targetLang, sourceLang, apiKey, modelName, textModelName, isOnline, isOfflineModeEnabled, offlineModelName, isOfflineModelReady, isOfflineModelInitializing, showNotification, onlineProvider, openaiApiUrl, isTwoStepJpCn, t, i18n, getOrCreateWorker]);

    useEffect(() => {
        messageHandlerRef.current = (event: MessageEvent) => {
            const { type, payload } = event.data;
            switch(type) {
                case 'init_done':
                    setIsOfflineModelInitialized(true);
                    if (OFFLINE_MODELS_TS.some(m => m.value === payload.modelIdentifier)) {
                        setDownloadProgress(prev => ({
                            ...prev,
                            [payload.modelIdentifier]: {
                                status: 'completed',
                                downloaded: 1,
                                total: 1,
                                percent: 100
                            }
                        }));
                    }
                    showNotification(t('notifications.offlineModelInitSuccess', { modelIdentifier: payload.modelIdentifier }), 'success');
                    setIsOfflineModelInitializing(false);
                    break;
                case 'download_progress':
                    // Transformers.js download progress
                    setDownloadProgress(prev => ({
                        ...prev,
                        [payload.modelSource]: {
                            status: payload.status === 'done' ? 'completed' : 'downloading',
                            downloaded: payload.loaded || 0,
                            total: payload.total || 0,
                            percent: payload.total ? Math.round((payload.loaded / payload.total) * 100) : 0
                        }
                    }));
                    break;
                case 'init_error':
                    setIsOfflineModelInitialized(false);
                    if (OFFLINE_MODELS_TS.some(m => m.value === payload.modelSource || m.value === offlineModelName)) {
                         setDownloadProgress(prev => ({
                             ...prev,
                             [payload.modelSource || offlineModelName]: {
                                 status: 'error',
                                 downloaded: 0,
                                 total: 0,
                                 percent: 0
                             }
                         }));
                    }
                    showNotification(payload.error || t('notifications.offlineModelInitFailed'), 'error');
                    console.error('Offline model init failed via worker:', payload.error);
                    setIsOfflineModelInitializing(false);
                    break;
                case 'unload_done':
                    setIsOfflineModelInitialized(false);
                    setIsOfflineModelInitializing(false);
                    break;
                case 'translation_chunk':
                    setTranslatedText(prev => prev.length === 0 ? payload.chunk.trimStart() : prev + payload.chunk);
                    break;
                case 'translation_done': {
                    const currentSourceLang = isReverseTranslateRef.current ? targetLang : sourceLang;
                    const currentTargetLang = isReverseTranslateRef.current ? sourceLang : targetLang;
                    const newHistoryItem: TranslationHistoryItem = {
                        id: Date.now(), inputText, translatedText: payload.result, sourceLang: currentSourceLang, targetLang: currentTargetLang,
                    };
                    setHistory(prevHistory => {
                        const updatedHistory = [newHistoryItem, ...prevHistory].slice(0, 50);
                        localStorage.setItem('translation-history', JSON.stringify(updatedHistory));
                        return updatedHistory;
                    });
                    setIsLoading(false);
                    break;
                }
                case 'translation_error':
                    showNotification(t('notifications.translationFailed', { errorMessage: payload.error }), 'error');
                    setIsLoading(false);
                    break;
                case 'translation_cancelled':
                    setIsLoading(false);
                    break;
                case 'extract_text_start':
                    // Do nothing, UI is already showing processing state
                    break;
                case 'extract_text_chunk':
                    setInputText(prev => {
                        if (prev === t('notifications.processingImage') || prev === '') {
                            return payload.chunk.trimStart();
                        }
                        return prev + payload.chunk;
                    });
                    break;
                case 'extract_text_done': {
                    const text = payload.text?.trim() || '';
                    setInputText(text);
                    setTranslatedText('');
                    if (!text) {
                        showNotification(t('notifications.noTextInImage'), "error");
                    } else {
                        performTranslateRef.current(text);
                    }
                    setIsLoading(false);
                    break;
                }
                case 'extract_text_error': {
                    const errMsg = payload?.error || 'Unknown error occurred during text extraction.';
                    showNotification(t('notifications.imageProcessingFailed', { errorMessage: errMsg }), 'error');
					setInputText(''); 
					setIsLoading(false);
                    break;
                }
                case 'extract_text_cancelled':
                    setInputText('');
                    showNotification(t('notifications.imageProcessingCancelled') || 'Image processing cancelled', 'info');
                    setIsLoading(false);
                    break;
                case 'transcribe_start':
                    // Do not clear text here, as we are appending chunks
                    break;
                case 'transcribe_chunk':
                    setInputText(prev => {
                        if (prev === t('notifications.transcribing')) {
                            return payload.chunk;
                        }
                        return prev + payload.chunk;
                    });
                    break;
                case 'transcribe_done':
                    setAsrBusy(false);
                    const transcribedText = payload.text?.trim() || '';
                    setIsLoading(false);
                    
                    if (payload.isChunk) {
                        setInputText(prev => prev + (prev.endsWith(' ') ? '' : ' '));
                    } else {
                        setIsTranscribing(false);
                        if (transcribedText) {
                            setInputText(transcribedText);
                            if (isAwaitingAstTranslation) {
                                setIsAwaitingAstTranslation(false);
                                performReverseTranslate(transcribedText);
                            }
                        } else {
                            setInputText(t('notifications.transcriptionFailedEmpty'));
                            setIsAwaitingAstTranslation(false);
                        }
                    }
                    break;
                case 'ast_chunk':
                    if (payload.transcription) {
                        setInputText(payload.transcription);
                    }
                    if (payload.translation) {
                        setTranslatedText(payload.translation);
                    }
                    break;
                case 'ast_done': {
                    setAsrBusy(false);
                    setIsTranscribing(false);
                    setIsLoading(false);
                    setIsAwaitingAstTranslation(false);
                    const transcription = payload.transcription?.trim() || '';
                    const translation = payload.translation?.trim() || '';
                    if (transcription && translation) {
                        setInputText(transcription);
                        setTranslatedText(translation);
                        const currentSourceLang = payload.isReverse ? targetLang : sourceLang;
                        const currentTargetLang = payload.isReverse ? sourceLang : targetLang;
                        const newHistoryItem: TranslationHistoryItem = {
                            id: Date.now(),
                            inputText: transcription,
                            translatedText: translation,
                            sourceLang: currentSourceLang,
                            targetLang: currentTargetLang,
                        };
                        setHistory(prevHistory => {
                            const updatedHistory = [newHistoryItem, ...prevHistory].slice(0, 50);
                            localStorage.setItem('translation-history', JSON.stringify(updatedHistory));
                            return updatedHistory;
                        });
                        isReverseTranslateRef.current = false;
                    } else if (transcription) {
                        setInputText(transcription);
                        if (payload.isReverse) {
                            performReverseTranslate(transcription);
                        } else {
                            performTranslateRef.current(transcription);
                        }
                    } else {
                        setInputText(t('notifications.transcriptionFailedEmpty'));
                        isReverseTranslateRef.current = false;
                    }
                    break;
                }
                case 'transcribe_error':
                    setAsrBusy(false);
                    setIsTranscribing(false);
                    const errorMessage = payload.error || 'Unknown transcription error.';
                    showNotification(t('notifications.transcriptionFailed', { errorMessage }), 'error');
                    setInputText(t('notifications.transcriptionFailed', { errorMessage }));
                    setIsLoading(false);
                    setIsAwaitingAstTranslation(false);
                    break;
                case 'transcribe_cancelled':
                    setAsrBusy(false);
                    setIsTranscribing(false);
                    setIsLoading(false);
                    setIsAwaitingAstTranslation(false);
                    break;
            }
        };
    }, [t, showNotification, inputText, sourceLang, targetLang, isAwaitingAstTranslation, performReverseTranslate, isReverseTranslateRef]);
    
    // --- Whisper Worker Logic (Offline ASR) ---
    const performReverseTranslateRef = useRef(performReverseTranslate);
    useEffect(() => {
        performReverseTranslateRef.current = performReverseTranslate;
    }, [performReverseTranslate]);

    const performTranslateRef = useRef(performTranslate);
    useEffect(() => {
        performTranslateRef.current = performTranslate;
    }, [performTranslate]);

    const isRealtimeAsrEnabledRef = useRef(isRealtimeAsrEnabled);
    useEffect(() => {
        isRealtimeAsrEnabledRef.current = isRealtimeAsrEnabled;
    }, [isRealtimeAsrEnabled]);

    const checkAllAsrCacheStatus = useCallback(async () => {
        const statuses: Record<string, boolean> = {};
        for (const model of ASR_MODELS) {
            statuses[model.id] = await checkAsrModelCacheStatus(model.id, model.quantization);
        }
        statuses['nemotron'] = await checkAsrModelCacheStatus('nemotron');
        statuses['qwen3'] = await checkAsrModelCacheStatus('qwen3');
        return statuses;
    }, []);

    const onAsrWorkerMessage = useCallback((e: MessageEvent<AppMessage>) => {
        const { type, payload } = e.data;
        switch (type) {
            case 'progress':
                if (payload.status === 'progress_total') {
                    setAsrLoadingProgress({ file: payload.name || payload.file || 'Loading model...', progress: payload.progress || 0 });
                } else if (payload.status === 'progress' || payload.status === 'download' || payload.status === 'init') {
                    setAsrLoadingProgress({ file: payload.name || payload.file || 'model_file', progress: payload.progress || 0 });
                } else if (payload.status === 'ready' || payload.status === 'done') {
                    setAsrLoadingProgress({ file: payload.name || payload.file || 'model_file', progress: 100 });
                }
                break;
            case 'error':
                setAsrBusy(false);
                showNotification(payload, 'error');
                setInputText(t('notifications.transcriptionFailed', { errorMessage: payload }));
                setIsAsrInitializing(false);
                setIsTranscribing(false);
                break;
            case 'loaded':
                setIsAsrInitialized(true);
                setIsAsrInitializing(false);
                checkAllAsrCacheStatus().then(setAsrModelsCacheStatus);
                break;
            case 'unloaded':
                setIsAsrInitialized(false);
                showNotification(t('notifications.asrModelUnloaded'), 'info');
                break;
            case 'transcription-partial':
                if (payload && typeof payload === 'object' && 'text' in payload) {
                    if (!(payload as any).stillBusy) {
                        setAsrBusy(false);
                    }
                    const partialStr = (payload as any).text;
                    if (typeof partialStr === 'string' && partialStr.trim()) {
                        setInputText(partialStr);
                    }
                } else {
                    setAsrBusy(false);
                    if (typeof payload === 'string' && payload.trim()) {
                        setInputText(payload);
                    }
                }
                break;
            case 'transcription':
                setAsrBusy(false);
                const { text, isFinal } = payload;
                const transcribedText = (text || '').trim();
                
                // Filter out common Whisper hallucinations and meaningless sounds
                const isMeaningless = !transcribedText || 
                    /^[^a-zA-Z0-9\p{L}]+$/u.test(transcribedText) || // Only punctuation/symbols
                    /^[\[\(].*[\]\)]$/.test(transcribedText) ||
                    ['恩', '嗯', '啊', '哦', '喔', '呃', 'um', 'uh', 'ah', 'oh'].includes(transcribedText.toLowerCase());
                
                if (isFinal) {
                    setIsTranscribing(false);
                    if (transcribedText && !isMeaningless) {
                        setInputText(transcribedText);
                        if (isReverseTranslateRef.current) {
                            performReverseTranslateRef.current(transcribedText);
                            isReverseTranslateRef.current = false;
                        } else if (isRealtimeAsrEnabledRef.current) {
                            performTranslateRef.current(transcribedText);
                        }
                    } else if (isMeaningless && transcribedText) {
                        // If it's meaningless but not empty, just show it but don't translate
                        setInputText(transcribedText);
                        isReverseTranslateRef.current = false;
                    } else {
                        setInputText(t('notifications.transcriptionFailedEmpty'));
                        isReverseTranslateRef.current = false;
                    }
                } else {
                    if (transcribedText) {
                        setInputText(transcribedText);
                    }
                }
                break;
            case 'log':
                //console.log('[ASR Worker]:', payload);	//Close ASR log
                break;
            default:
                break;
        }
    }, [showNotification, checkAllAsrCacheStatus, t]);

    const onAsrWorkerMessageRef = useRef(onAsrWorkerMessage);
    useEffect(() => {
        onAsrWorkerMessageRef.current = onAsrWorkerMessage;
    }, [onAsrWorkerMessage]);

    const initializeAsrWorker = useCallback(() => {
        if (asrWorkerRef.current) {
            asrWorkerRef.current.terminate();
        }
        
        let newWorker: Worker;
        if (asrEngine === 'nemotron') {
            newWorker = new Worker(new URL('./workers/nemotron.worker.ts', import.meta.url), {
                type: 'module',
            });
        } else if (asrEngine === 'qwen3') {
            newWorker = new Worker(new URL('./workers/qwen3ASR.worker.ts', import.meta.url), {
                type: 'module',
            });
        } else {
            newWorker = new Worker(new URL('./workers/transformersASR.worker.ts', import.meta.url), {
                type: 'module',
            });
        }
        newWorker.addEventListener('message', (e) => {
            onAsrWorkerMessageRef.current(e);
        });
        newWorker.onerror = (err) => {
            console.error('ASR Worker error:', err);
            setAsrBusy(false);
            setIsAsrInitializing(false);
            setIsTranscribing(false);
            showNotification(`ASR worker error: ${err.message || 'Unknown error'}`, 'error');
        };
        asrWorkerRef.current = newWorker;
    }, [asrEngine, setAsrBusy, showNotification]);

    // Effect to manage ASR Worker creation and destruction, ensuring listeners are always up-to-date
    useEffect(() => {
        if (isOfflineAsrEnabled) {
            initializeAsrWorker();
        }
        
        // Cleanup function for when the component unmounts or offline ASR is disabled or engine changes
        return () => {
            if (asrWorkerRef.current) {
                asrWorkerRef.current.terminate();
                asrWorkerRef.current = null;
                setIsAsrInitialized(false);
                setIsAsrInitializing(false);
            }
        };
    }, [isOfflineAsrEnabled, asrEngine, initializeAsrWorker]);


    // --- Common Effects ---
    useEffect(() => {
        const fetchStatuses = async () => {
            const statuses: Record<string, DownloadProgress> = {};
            for (const model of [...OFFLINE_MODELS, ...OFFLINE_MODELS_TS]) {
                if (model.value) {
                     statuses[model.value] = await downloadManager.getStatus(model.value, (model as any).dtype);
                }
            }
            setDownloadProgress(statuses);
        };
        fetchStatuses();
        
        checkAllAsrCacheStatus().then(statuses => {
            setAsrModelsCacheStatus(statuses);
        });

    }, [checkAllAsrCacheStatus]); 

    useEffect(() => {
        const handleOnline = () => setIsOnline(true);
        const handleOffline = () => setIsOnline(false);
        window.addEventListener('online', handleOnline);
        window.addEventListener('offline', handleOffline);
        return () => {
            window.removeEventListener('online', handleOnline);
            window.removeEventListener('offline', handleOffline);
        };
    }, []);
    
    useEffect(() => {
        // Load settings from localStorage (ASR settings are already lazily initialized in useState)
        const savedApiKey = localStorage.getItem('api-key');
        if (savedApiKey) setApiKey(savedApiKey);
        
        const savedModelName = localStorage.getItem('model-name');
        if (savedModelName) setModelName(savedModelName);

        const savedProvider = localStorage.getItem('online-provider');
        if (savedProvider) setOnlineProvider(savedProvider);

        const savedUrl = localStorage.getItem('openai-api-url');
        if (savedUrl) setOpenaiApiUrl(savedUrl);

        const savedHfApiKey = localStorage.getItem('hf-api-key');
        if (savedHfApiKey) setHuggingFaceApiKey(savedHfApiKey);
        
        const savedOfflineModel = localStorage.getItem('offline-model-name');
        if (savedOfflineModel) setOfflineModelName(savedOfflineModel);

        setIsOfflineModeEnabled(safeJsonParse(localStorage.getItem('offline-mode-enabled'), false));
        setIsTwoStepJpCn(safeJsonParse(localStorage.getItem('is-two-step-jp-cn-enabled'), false));
        setIsOfflineTtsEnabled(safeJsonParse(localStorage.getItem('tts-enabled'), false));

        const savedTtsVoice = localStorage.getItem('tts-voice-uri');
        if (savedTtsVoice) setOfflineTtsVoiceURI(savedTtsVoice);

        setOfflineTtsRate(safeJsonParse(localStorage.getItem('tts-rate'), 1));
        setOfflineTtsPitch(safeJsonParse(localStorage.getItem('tts-pitch'), 1));
        setOfflineMaxTokens(safeJsonParse(localStorage.getItem('offline-max-tokens'), 2048));
        setOfflineTopK(safeJsonParse(localStorage.getItem('offline-top-k'), 40));
        setOfflineTemperature(safeJsonParse(localStorage.getItem('offline-temperature'), 0.3));
        setOfflineRandomSeed(safeJsonParse(localStorage.getItem('offline-random-seed'), 1));
        setOfflineSupportAudio(safeJsonParse(localStorage.getItem('offline-support-audio'), false));
        setOfflineAudioRealtime(safeJsonParse(localStorage.getItem('offline-audio-realtime'), false));
        setOfflineMaxNumImages(safeJsonParse(localStorage.getItem('offline-max-num-images'), 0));

        const savedOcrModel = localStorage.getItem('selected-ocr-model');
        if (savedOcrModel && Object.prototype.hasOwnProperty.call(OCR_MODELS, savedOcrModel)) {
            setSelectedOcrModel(savedOcrModel as keyof typeof OCR_MODELS);
        }

        setIsOcrAutoInitEnabled(safeJsonParse(localStorage.getItem('is-ocr-auto-init-enabled'), false));
        setHistory(safeJsonParse<TranslationHistoryItem[]>(localStorage.getItem('translation-history'), []));
    }, []);

    useEffect(() => {
        if (!('speechSynthesis' in window)) return;
        const loadVoices = () => setVoices(window.speechSynthesis.getVoices());
        window.speechSynthesis.addEventListener('voiceschanged', loadVoices);
        loadVoices();
        return () => {
            window.speechSynthesis.removeEventListener('voiceschanged', loadVoices);
        };
    }, []);

    useEffect(() => {
        localStorage.setItem('source-lang', sourceLang.code);
    }, [sourceLang]);

    useEffect(() => {
        localStorage.setItem('target-lang', targetLang.code);
    }, [targetLang]);

    // --- Loading Queue Logic ---

    // Queue LLM initialization
    useEffect(() => {
        const modelToLoad = isModelDownloaded ? offlineModelName : null;
        if (isOfflineModeEnabled && modelToLoad && !isOfflineModelInitialized && !isOfflineModelInitializing) {
            setLoadingQueue(q => q.includes('llm') ? q : [...q, 'llm']);
        }
    }, [isModelDownloaded, offlineModelName, isOfflineModeEnabled, isOfflineModelInitialized, isOfflineModelInitializing]);

    // Unload LLM when disabled or model changed
    const previousOfflineModelRef = useRef(offlineModelName);
    
    useEffect(() => {
        if (!isOfflineModeEnabled && (isOfflineModelInitialized || isOfflineModelInitializing)) {
            if (workerRef.current) {
                console.log('Requesting offline model unload. (Offline mode disabled)');
                workerRef.current.postMessage({ type: 'unload' });
            }
        } else if (isOfflineModeEnabled && offlineModelName !== previousOfflineModelRef.current) {
             //console.log(`[App] Model changed from ${previousOfflineModelRef.current} to ${offlineModelName} - Unloading previous`);
             if (workerRef.current && (isOfflineModelInitialized || isOfflineModelInitializing)) {
                 workerRef.current.postMessage({ type: 'unload' });
             }
             setIsOfflineModelInitialized(false);
             setIsOfflineModelInitializing(false);
        }
        previousOfflineModelRef.current = offlineModelName;
    }, [isOfflineModeEnabled, offlineModelName, isOfflineModelInitialized, isOfflineModelInitializing]);

    // Notify Nemotron worker when profile or beam width changes while already initialized
    useEffect(() => {
        if (isOfflineAsrEnabled && asrEngine === 'nemotron' && isAsrInitialized && !isAsrInitializing && asrWorkerRef.current) {
            setIsAsrInitializing(true);
            asrWorkerRef.current.postMessage({ type: 'load', payload: { asrProfile, asrBeamWidth } });
        }
    }, [asrProfile, asrBeamWidth]);

    // Queue ASR initialization
    useEffect(() => {
        if (isOfflineAsrEnabled && (asrModelId || asrEngine === 'nemotron' || asrEngine === 'qwen3') && !isAsrInitialized && !isAsrInitializing) {
            const checkAndQueue = async () => {
                const targetId = asrEngine === 'nemotron' ? 'nemotron' : (asrEngine === 'qwen3' ? 'qwen3' : asrModelId);
                const isCached = await checkAsrModelCacheStatus(targetId);
                if (isCached) {
                    setLoadingQueue(q => q.includes('asr') ? q : [...q, 'asr']);
                }
            };
            checkAndQueue();
        }
    }, [isOfflineAsrEnabled, asrModelId, asrEngine, isAsrInitialized, isAsrInitializing]);
    
    // Queue OCR initialization
    useEffect(() => {
        if (isOcrAutoInitEnabled && ocrEngineStatus === 'uninitialized') {
             setLoadingQueue(q => q.includes('ocr') ? q : [...q, 'ocr']);
        }
    }, [isOcrAutoInitEnabled, ocrEngineStatus]);

    // Central orchestrator for the loading queue
    useEffect(() => {
        const isBusy = isOfflineModelInitializing || isAsrInitializing || ocrEngineStatus === 'initializing';
        if (isBusy || loadingQueue.length === 0) {
            return; // Wait until the current task is done or if the queue is empty
        }

        const nextTask = loadingQueue[0];        
        // Dequeue the task
        setLoadingQueue(q => q.slice(1));

        if (nextTask === 'llm') {
            const modelToLoad = offlineModelName;
            //console.log(`[Orchestrator] Sending init for LLM. Engine flag check!`, { modelToLoad });
            setIsOfflineModelInitializing(true);
            setIsOfflineModelInitialized(false);
            
            const isTSModel = OFFLINE_MODELS_TS.some(m => m.value === modelToLoad);
            //console.log(`[Orchestrator] isTSModel?`, isTSModel);
            
            if (isTSModel) {
                 const model = OFFLINE_MODELS_TS.find(m => m.value === modelToLoad);
                 downloadManager.resolveDtypeForModel(modelToLoad, model?.dtype || 'q4').then(resolvedDtype => {
                     const options = {
                         maxTokens: offlineMaxTokens, topK: offlineTopK, temperature: offlineTemperature,
                         randomSeed: offlineRandomSeed, supportAudio: offlineSupportAudio, audioRealtime: offlineAudioRealtime, maxNumImages: offlineMaxNumImages,
                         dtype: resolvedDtype,
                         generationMode: model?.generationMode || 'Gemma4ForConditionalGeneration'
                     };
                     getOrCreateWorker().postMessage({ type: 'init', payload: { engine: 'transformers', modelSource: modelToLoad, options } });
                 }).catch(err => {
                     const message = err instanceof Error ? err.message : t('notifications.offlineModelInitFailed');
                     showNotification(message, 'error');
                     setIsOfflineModelInitializing(false);
                 });
            } else {
                 downloadManager.getModelAsBlob(modelToLoad).then(modelBlob => {
                    if (!modelBlob) throw new Error(`Model blob for ${modelToLoad} not found.`);
                    const options = {
                        maxTokens: offlineMaxTokens, topK: offlineTopK, temperature: offlineTemperature,
                        randomSeed: offlineRandomSeed, supportAudio: offlineSupportAudio, audioRealtime: offlineAudioRealtime, maxNumImages: offlineMaxNumImages,
                    };
                    const engine = modelToLoad.toLowerCase().includes('gemma-4') ? 'litert-lm' : 'mediapipe';
                    getOrCreateWorker().postMessage({ type: 'init', payload: { engine, modelBlob, modelSource: modelToLoad, options } });
                 }).catch(err => {
                    const message = err instanceof Error ? err.message : t('notifications.offlineModelInitFailed');
                    showNotification(message, 'error');
                    setIsOfflineModelInitializing(false);
                 });
            }
        } else if (nextTask === 'asr') {
            if (asrEngine === 'nemotron') {
                if (asrWorkerRef.current) {
                    setIsAsrInitializing(true);
                    setAsrLoadingProgress({ file: '', progress: 0 });
                    asrWorkerRef.current.postMessage({ type: 'load', payload: { asrProfile, asrBeamWidth } });
                }
            } else if (asrEngine === 'qwen3') {
                if (asrWorkerRef.current) {
                    setIsAsrInitializing(true);
                    setAsrLoadingProgress({ file: '', progress: 0 });
                    asrWorkerRef.current.postMessage({ type: 'load', payload: {} });
                }
            } else {
                const model = ASR_MODELS.find(m => m.id === asrModelId);
                if (model && asrWorkerRef.current) {
                    setIsAsrInitializing(true);
                    setAsrLoadingProgress({ file: '', progress: 0 });
                    asrWorkerRef.current.postMessage({ type: 'load', payload: { modelId: model.id, quantization: model.quantization } });
                }
            }
        } else if (nextTask === 'ocr') {
            const ocrModelConfig = { key: selectedOcrModel, ...OCR_MODELS[selectedOcrModel].paths };
            initializeOcr(ocrModelConfig);
        }
    }, [
        loadingQueue, isOfflineModelInitializing, isAsrInitializing, ocrEngineStatus,
        offlineModelName, asrModelId, selectedOcrModel, asrEngine, asrProfile, asrBeamWidth,
        offlineMaxTokens, offlineTopK, offlineTemperature, offlineRandomSeed, offlineSupportAudio, offlineAudioRealtime, offlineMaxNumImages,
        getOrCreateWorker, initializeOcr, showNotification, t
    ]);


    const handleTranslate = useCallback(() => {
        performTranslate(inputText);
    }, [inputText, performTranslate]);

    const handleCancelTranslation = useCallback(() => {
        if (isOfflineModeEnabled) {
            if (workerRef.current) {
                workerRef.current.postMessage({ type: 'cancel_translation' });
            }
        } else {
            translationAbortControllerRef.current?.abort();
        }
        
        if (asrWorkerRef.current) {
            asrWorkerRef.current.postMessage({ type: 'cancel' });
        }
        
        if (audioAbortControllerRef.current) {
            audioAbortControllerRef.current.abort();
            audioAbortControllerRef.current = null;
        }
        setIsTranscribing(false);
    }, [isOfflineModeEnabled]);

    const handleSwapLanguages = useCallback(() => {
        if (sourceLang.code === 'auto') return;
        setSourceLang(targetLang);
        setTargetLang(sourceLang);
        setInputText(translatedText);
        setTranslatedText(inputText);
    }, [sourceLang, targetLang, inputText, translatedText]);

    const handleSpeak = useCallback(async (gender: 'female' | 'male') => {
        if (!translatedText) return;

        // Stop any current speech
        if (window.speechSynthesis.speaking) {
            window.speechSynthesis.cancel();
            if (isSpeaking && (isOfflineTtsEnabled || speakingGender === gender)) {
                setIsSpeaking(false);
                setSpeakingGender(null);
                return;
            }
        }

        setIsSpeaking(true);
        setSpeakingGender(gender); // Simplified logic for gender UI state

        // Browser/Offline TTS
        if (!('speechSynthesis' in window)) {
             setIsSpeaking(false);
             setSpeakingGender(null);
             return;
        }

        const utterance = new SpeechSynthesisUtterance(translatedText);
        utterance.lang = normalizeWebSpeechLang(targetLang.code);

        if (isOfflineTtsEnabled) {
            const selectedVoice = voices.find(v => v.voiceURI === offlineTtsVoiceURI);
            if (selectedVoice) {
                utterance.voice = selectedVoice;
            }
            utterance.rate = offlineTtsRate;
            utterance.pitch = offlineTtsPitch;
        } else {
            const langVoices = filterVoicesForLanguage(voices, targetLang.code);

            if (langVoices.length > 0) {
                const femaleVoice = langVoices.find(v => /female|women|girl|mei-jia|zira|ayumi|kyoko|xiaoxiao|yating|sin-ji/i.test(v.name));
                const maleVoice = langVoices.find(v => /male|men|boy|liang|ichiro|yunxi|danny|yunjhe/i.test(v.name));
                let selectedVoice: SpeechSynthesisVoice | undefined;
                if (gender === 'female') {
                    selectedVoice = femaleVoice || langVoices.find(v => v !== maleVoice) || langVoices[0];
                } else {
                    selectedVoice = maleVoice || langVoices.find(v => v !== femaleVoice) || langVoices[0];
                }
                utterance.voice = selectedVoice;
            }
        }

        utterance.onstart = () => {
            setIsSpeaking(true);
            setSpeakingGender(isOfflineTtsEnabled ? null : gender);
        };
        utterance.onend = () => {
            setIsSpeaking(false);
            setSpeakingGender(null);
        };
        utterance.onerror = (event) => {
            console.error('SpeechSynthesisUtterance.onerror', event);
            showNotification(t('notifications.speechError', { error: event.error }), 'error');
            setIsSpeaking(false);
            setSpeakingGender(null);
        };
        window.speechSynthesis.speak(utterance);
    }, [translatedText, targetLang, voices, isSpeaking, speakingGender, showNotification, isOfflineTtsEnabled, offlineTtsVoiceURI, offlineTtsRate, offlineTtsPitch, t, isOnline, onlineProvider, apiKey]);

    // Recording Logic
    const handleStopRecording = () => {
        if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
            mediaRecorderRef.current.stop();
        }
        if (audioAbortControllerRef.current) {
            audioAbortControllerRef.current.abort();
            audioAbortControllerRef.current = null;
        }
    };

    const handleStartRecording = (
        onStop: (audioBlob: Blob, rawSamples?: Float32Array) => void,
        onDataAvailable?: (audioBlob: Blob, rawSamples?: Float32Array) => void,
        onChunkAvailable?: (audioBlob: Blob, rawSamples?: Float32Array) => void,
        preferRawFloat32: boolean = false
    ) => {
        if (isRecording || isAstRecording) return;

        // WebGPU Resource Arbitration: If an offline LLM (@litert-lm/core) translation is currently running,
        // cancel it immediately so the mobile GPU command queue is 100% free for realtime ASR!
        if (isOfflineModeEnabled && isLoading && workerRef.current) {
            workerRef.current.postMessage({ type: 'cancel_translation' });
            setIsLoading(false);
        }

        setAsrBusy(false);

        navigator.mediaDevices.getUserMedia({
            audio: {
                channelCount: 1,
                sampleRate: 16000,
                echoCancellation: true,
                noiseSuppression: isNoiseCancellationEnabled,
                autoGainControl: true,
            }
        })
            .then(async stream => {
                lastProcessedSampleIndexRef.current = 0;
                onStopRecordingCallbackRef.current = onStop as any;

                const isMobileDevice = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
                const audioContext = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });
                const connectedNodes: AudioNode[] = [];
                let processor: AudioWorkletNode | null = null;
                let silentGain: GainNode | null = null;
                let channel: MessageChannel | null = null;

                try {
                    if (audioContext.state === 'suspended') {
                        await audioContext.resume().catch(() => {});
                    }
                    const source = audioContext.createMediaStreamSource(stream);
                    connectedNodes.push(source);
                    let lastNode: AudioNode = source;

                    if (isNoiseCancellationEnabled) {
                        const filter = audioContext.createBiquadFilter();
                        filter.type = 'highpass';
                        filter.frequency.value = 100;
                        lastNode.connect(filter);
                        connectedNodes.push(filter);
                        lastNode = filter;
                    }

                    if (audioGainValue && audioGainValue !== 1.0) {
                        const gainNode = audioContext.createGain();
                        gainNode.gain.value = audioGainValue;
                        lastNode.connect(gainNode);
                        connectedNodes.push(gainNode);
                        lastNode = gainNode;
                    }

                    // Upgraded Worklet v3: built-in anti-aliased downsampler to 16000Hz + direct MessagePort transfer to vad.worker.ts!
                    // Audio frames bypass the Main Thread completely (AudioWorklet -> MessageChannel -> VAD Web Worker).
                    if (!(globalThis as any).fluidVadWorkletV3Url) {
                        const workletCode = `
                        class FluidVadProcessor extends AudioWorkletProcessor {
                          constructor() {
                            super();
                            this._buffer = new Float32Array(512);
                            this._fill = 0;
                            this._resamplePos = 0;
                            this._outPort = null;
                            this.port.onmessage = (e) => {
                              if (e.data && e.data.type === 'set-port' && e.ports && e.ports[0]) {
                                this._outPort = e.ports[0];
                              }
                            };
                          }
                          _emitFrame() {
                            const frame = this._buffer.slice();
                            const targetPort = this._outPort || this.port;
                            targetPort.postMessage(frame.buffer, [frame.buffer]);
                            this._fill = 0;
                          }
                          process(inputs) {
                            const channel = inputs[0] && inputs[0][0];
                            if (!channel || channel.length === 0) return true;
                            const inRate = sampleRate || 16000;
                            if (inRate === 16000) {
                              let offset = 0;
                              while (offset < channel.length) {
                                const take = Math.min(this._buffer.length - this._fill, channel.length - offset);
                                this._buffer.set(channel.subarray(offset, offset + take), this._fill);
                                this._fill += take;
                                offset += take;
                                if (this._fill === this._buffer.length) {
                                  this._emitFrame();
                                }
                              }
                            } else {
                              const ratio = inRate / 16000;
                              let pos = this._resamplePos;
                              while (pos < channel.length) {
                                const idx = Math.floor(pos);
                                const endIdx = Math.min(channel.length, Math.ceil(pos + ratio));
                                let sum = 0;
                                let count = 0;
                                for (let k = idx; k < endIdx; k++) {
                                  sum += channel[k];
                                  count++;
                                }
                                this._buffer[this._fill++] = count > 0 ? (sum / count) : channel[idx];
                                if (this._fill === this._buffer.length) {
                                  this._emitFrame();
                                }
                                pos += ratio;
                              }
                              this._resamplePos = pos - channel.length;
                            }
                            return true;
                          }
                        }
                        registerProcessor("fluidvad-processor", FluidVadProcessor);
                        `;
                        const blob = new Blob([workletCode], { type: 'application/javascript' });
                        (globalThis as any).fluidVadWorkletV3Url = URL.createObjectURL(blob);
                    }

                    await audioContext.audioWorklet.addModule((globalThis as any).fluidVadWorkletV3Url);
                    processor = new AudioWorkletNode(audioContext, "fluidvad-processor");
                    connectedNodes.push(processor);

                    // Trigger interval: aligned to Nemotron block cadence (~448ms desktop / ~576ms mobile), ~512ms mobile / ~384ms desktop for Qwen3/Whisper
                    const streamIntervalFrames = asrEngine === 'nemotron' ? (isMobileDevice ? 18 : 14) : (isMobileDevice ? 16 : 12);
                    const activeCallback = onDataAvailable || onChunkAvailable;

                    // Direct zero-main-thread pipe: AudioWorkletNode.port <-> MessageChannel <-> vadWorkerRef
                    channel = new MessageChannel();
                    processor.port.postMessage({ type: 'set-port' }, [channel.port1]);

                    // Connect processor to a silent GainNode (gain = 0) before destination to prevent mic feedback on mobile speakers
                    silentGain = audioContext.createGain();
                    silentGain.gain.value = 0;
                    connectedNodes.push(silentGain);
                    lastNode.connect(processor);
                    processor.connect(silentGain);
                    silentGain.connect(audioContext.destination);

                    let isStopped = false;
                    const cleanupAudioResources = () => {
                        if (vadWorkerRef.current) {
                            vadWorkerRef.current.onmessage = null;
                        }
                        try { channel?.port1.close(); } catch {}
                        try { channel?.port2.close(); } catch {}
                        stream.getTracks().forEach(track => track.stop());
                        for (const node of connectedNodes) {
                            try { node.disconnect(); } catch {}
                        }
                        try { processor?.port.close(); } catch {}
                        audioContext.close().catch(() => {});
                        mediaRecorderRef.current = null;
                        onStopRecordingCallbackRef.current = null;
                        setIsRecording(false);
                        setIsAstRecording(false);
                    };

                    const finishWithSamples = (finalSamples: Float32Array) => {
                        if (isStopped) return;
                        isStopped = true;
                        if (mediaRecorderRef.current) {
                            mediaRecorderRef.current.state = 'inactive';
                        }
                        let finalBlob = new Blob([], { type: 'audio/wav' });
                        if (finalSamples.length > 0 && !preferRawFloat32) {
                            finalBlob = float32SamplesToWavBlob(finalSamples, 16000);
                        }
                        const stopCb = onStopRecordingCallbackRef.current;
                        cleanupAudioResources();
                        if (stopCb) {
                            stopCb(finalBlob, finalSamples);
                        }
                    };

                    if (vadWorkerRef.current) {
                        vadWorkerRef.current.onmessage = (e: MessageEvent) => {
                            const { type, samples } = e.data || {};
                            if (type === 'stream-chunk' && activeCallback && !isStopped) {
                                const chunk = samples instanceof Float32Array ? samples : new Float32Array(samples);
                                if (preferRawFloat32) {
                                    activeCallback(new Blob([], { type: 'audio/wav' }), chunk);
                                } else {
                                    const blob = float32SamplesToWavBlob(chunk, 16000);
                                    activeCallback(blob, chunk);
                                }
                            } else if ((type === 'speech-end' || type === 'stopped') && !isStopped) {
                                const finalSamples = samples instanceof Float32Array ? samples : new Float32Array(samples || 0);
                                finishWithSamples(finalSamples);
                            }
                        };

                        vadWorkerRef.current.postMessage(
                            {
                                type: 'start',
                                payload: {
                                    isMobileDevice,
                                    intervalFrames: streamIntervalFrames,
                                    enableStreaming: Boolean(activeCallback)
                                }
                            },
                            [channel.port2]
                        );
                    }

                    mediaRecorderRef.current = {
                        state: 'recording',
                        stop: () => {
                            if (isStopped || !mediaRecorderRef.current || mediaRecorderRef.current.state === 'inactive') return;
                            mediaRecorderRef.current.state = 'inactive';
                            if (vadWorkerRef.current) {
                                vadWorkerRef.current.postMessage({ type: 'stop' });
                            } else {
                                finishWithSamples(new Float32Array(0));
                            }
                        },
                        mimeType: 'audio/wav'
                    };
                } catch (setupErr) {
                    try { channel?.port1.close(); } catch {}
                    try { channel?.port2.close(); } catch {}
                    stream.getTracks().forEach(track => track.stop());
                    for (const node of connectedNodes) {
                        try { node.disconnect(); } catch {}
                    }
                    audioContext.close().catch(() => {});
                    throw setupErr;
                }
            })
            .catch(err => {
                showNotification(`Could not start recording: ${err.message}`, 'error');
                setIsRecording(false);
                setIsAstRecording(false);
            });
    };

    // Memoized Callbacks for Web Speech to prevent infinite loops
    const handleWebSpeechResult = useCallback((transcript: string, isFinal: boolean) => {
        const transcribedText = transcript.trim();
        const isMeaningless = !transcribedText || 
            /^[^a-zA-Z0-9\p{L}]+$/u.test(transcribedText) || 
            /^[\[\(].*[\]\)]$/.test(transcribedText) || 
            ['恩', '嗯', '啊', '哦', '喔', '呃', 'um', 'uh', 'ah', 'oh'].includes(transcribedText.toLowerCase());

        setInputText(transcript);
        if (isFinal) {
            setIsRecording(false);
            setIsAstRecording(false);
            if (transcribedText && !isMeaningless) {
                if (isReverseTranslateRef.current) {
                    performReverseTranslateRef.current(transcript);
                    isReverseTranslateRef.current = false;
                } else if (isRealtimeAsrEnabledRef.current) {
                    performTranslateRef.current(transcript);
                }
            } else {
                isReverseTranslateRef.current = false;
            }
        }
    }, []);

    const handleWebSpeechError = useCallback((error: string) => {
        showNotification(t('notifications.speechRecognitionError', { error }), 'error');
    }, [showNotification, t]);

    const handleWebSpeechEnd = useCallback(() => {
        setIsRecording(false);
        setIsAstRecording(false);
        isReverseTranslateRef.current = false;
    }, []);

    // Create a stable callback for onStart to prevent infinite loops
    const handleWebSpeechStart = useCallback(() => {
        // No-op or logic if needed
    }, []);

    const webSpeech = useWebSpeech({
        onResult: handleWebSpeechResult,
        onError: handleWebSpeechError,
        onStart: handleWebSpeechStart,
        onEnd: handleWebSpeechEnd,
    });

    const stopAllRecordings = useCallback(() => {
        if (isGeminiLiveModel) {
            liveServiceRef.current?.stop();
        } else if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
            mediaRecorderRef.current.stop();
        } else if (webSpeech.isListening) {
            webSpeech.stopRecognition();
        }
    }, [webSpeech, isGeminiLiveModel]);

    useEffect(() => {
        // Only apply 30-second countdown if realtime ASR is disabled AND we are using offline ASR (Whisper)
        // Whisper has a strict 30-second audio limit.
        const shouldCountdown = isOfflineAsrEnabled && !isRealtimeAsrEnabled && (isRecording || isAstRecording);
        
        if (shouldCountdown) {
            setRecordingCountdown(30);
            countdownTimerRef.current = window.setInterval(() => {
                setRecordingCountdown(prev => {
                    if (prev !== null && prev <= 1) {
                        if (countdownTimerRef.current) {
                            clearInterval(countdownTimerRef.current);
                            countdownTimerRef.current = null;
                        }
                        stopAllRecordings();
                        return null;
                    }
                    return prev !== null ? prev - 1 : null;
                });
            }, 1000);
        } else {
            if (countdownTimerRef.current) {
                clearInterval(countdownTimerRef.current);
                countdownTimerRef.current = null;
            }
            setRecordingCountdown(null);
        }
        return () => {
            if (countdownTimerRef.current) clearInterval(countdownTimerRef.current);
        };
    }, [isRecording, isAstRecording, stopAllRecordings, isRealtimeAsrEnabled, isOfflineAsrEnabled]);


    const handleToggleRecording = useCallback(() => {
        if (isGeminiLiveModel) {
            if (isRecording) {
                liveServiceRef.current?.stop();
                setIsRecording(false);
                isReverseTranslateRef.current = false;
            } else {
                if (isAstRecording) {
                    liveServiceRef.current?.stop();
                    setIsAstRecording(false);
                }
				accumulatedInputRef.current = '';
                accumulatedTranslatedRef.current = '';
                currentActiveInputRef.current = '';
                currentActiveTranslatedRef.current = '';
                setInputText('');
                setIsRecording(true);
                isReverseTranslateRef.current = false;
                setInputText(t('notifications.liveTranslateListening'));
                const targetLangCode = targetLang.code === 'auto' ? 'zh-TW' : targetLang.code;
                liveServiceRef.current?.start(apiKey, targetLangCode, {
                    model: 'gemini-4-live-translate',
                    systemInstruction: `You are a professional real-time speech translator. Translate spoken input naturally and accurately into ${t(targetLang.name)} (${targetLangCode}). Output ONLY the translation without explanations or conversational filler.`,
                    echoTargetLanguage: true,
                    enableAudioPlayback: false,
                });
            }
            return;
        }

        const isCurrentlyRecording = isRecording || (!isOfflineAsrEnabled && isWebSpeechApiEnabled && webSpeech.isListening && !isReverseTranslateRef.current);
        if (isCurrentlyRecording) {
            if (isOfflineAsrEnabled || !isWebSpeechApiEnabled) {
                handleStopRecording();
            } else {
                webSpeech.stopRecognition();
            }
        } else {
            if (isAstRecording) handleStopRecording();
            if (sourceLang.code === 'auto' && (isOfflineAsrEnabled || !isWebSpeechApiEnabled)) {
                 showNotification(t('notifications.selectLanguageError'), 'info');
                 return;
            }
            
            setInputText('');
            setIsRecording(true);
            setInputText(t('translationInput.placeholderListening'));

            if (isOfflineAsrEnabled) {
                // Offline ASR Path (Nemotron / Qwen3 / Whisper) - Direct zero-copy 16kHz Float32Array!
                handleStartRecording(async (_audioBlob, rawSamples) => {
                    if (!isRealtimeAsrEnabled) {
                        setInputText(t('notifications.transcribing'));
                    }
                    setIsTranscribing(true);
                    try {
                        const audioData = (rawSamples && rawSamples.length > 0)
                            ? rawSamples
                            : await processAudioForTranscription(_audioBlob, { noiseSuppression: false, gain: 1.0 });
                        if (asrWorkerRef.current) {
                            asrWorkerRef.current.postMessage({ 
                                type: 'transcribe', 
                                payload: { 
                                    audio: audioData, 
                                    asrLanguage: sourceLang.asrCode,
                                    promptLanguage: sourceLang.code,
                                    isFinal: true
                                } 
                            });
                        } else {
                            throw new Error('ASR Worker is not initialized.');
                        }
                    } catch (err) {
                        console.error(err);
                        setInputText('');
                        setIsTranscribing(false);
                        const message = err instanceof Error ? err.message : 'Transcription failed.';
                        showNotification(message, 'error');
                    }
                }, isRealtimeAsrEnabled ? async (_audioBlob, rawSamples) => {
                    if (isAsrProcessingRef.current) return;
                    try {
                        setAsrBusy(true);
                        const audioData = (rawSamples && rawSamples.length > 0)
                            ? rawSamples
                            : await processAudioForTranscription(_audioBlob, { noiseSuppression: false, gain: 1.0 });
                        // Minimum samples check: 4800 samples (0.3s) for Nemotron, 8000 samples (0.5s) for Qwen3/Whisper
                        const minSamples = asrEngine === 'nemotron' ? 4800 : 8000;
                        if (audioData.length < minSamples) {
                            setAsrBusy(false);
                            return;
                        }
                        if (asrWorkerRef.current) {
                            asrWorkerRef.current.postMessage(
                                { 
                                    type: 'transcribe', 
                                    payload: { 
                                        audio: audioData, 
                                        asrLanguage: sourceLang.asrCode,
                                        promptLanguage: sourceLang.code,
                                        isFinal: false
                                    } 
                                },
                                [audioData.buffer]
                            );
                        } else {
                            setAsrBusy(false);
                        }
                    } catch (err) {
                        console.error(err);
                        setAsrBusy(false);
                    }
                } : undefined, undefined, true);
            } else if (isWebSpeechApiEnabled) { 
                webSpeech.startRecognition(sourceLang.code);
            } else if (isOfflineModeEnabled && offlineSupportAudio) {
                // Gemma-4 LiteRT-LM uses single-pass native AST; Gemma-3N keeps two-step ASR
                const isGemma4LiteRtModel =
                    !OFFLINE_MODELS_TS.some(m => m.value === offlineModelName) &&
                    offlineModelName.toLowerCase().includes('gemma-4');
                if (isOfflineModelReady) {
                     setInputText(t('notifications.transcribing'));
                     setIsTranscribing(true);
                     if (isGemma4LiteRtModel) {
                         setTranslatedText('');
                         setIsLoading(true);
                     }
                     handleStartRecording(async (audioBlob, rawSamples) => {
                        const pcmWavBlob = (rawSamples && rawSamples.length > 0)
                            ? float32SamplesToWavBlob(rawSamples, 16000)
                            : audioBlob;
                        
                        const worker = getOrCreateWorker();
                        worker.postMessage({ 
                            type: 'transcribe', 
                            payload: { 
                                audioData: pcmWavBlob, 
                                sourceLang: sourceLang.code === 'auto' ? 'Auto Detect' : sourceLang.code,
                                ...(isGemma4LiteRtModel ? {
                                    targetLang: targetLang.code,
                                    useNativeAst: true,
                                    isReverse: false,
                                } : {}),
                                isStream: false
                            } 
                        });
                     }, undefined, offlineAudioRealtime ? async (_audioBlob, rawSamples) => {
                        if (isAsrProcessingRef.current || !rawSamples) return;
                        try {
                            setAsrBusy(true);
                            const newAudioData = rawSamples.subarray(lastProcessedSampleIndexRef.current);
                            lastProcessedSampleIndexRef.current = rawSamples.length;

                            if (newAudioData.length === 0) {
                                setAsrBusy(false);
                                return;
                            }

                            const pcmWavBlob = float32SamplesToWavBlob(newAudioData, 16000);
                            const worker = getOrCreateWorker();
                            worker.postMessage({ 
                                type: 'transcribe', 
                                payload: { 
                                    audioData: pcmWavBlob, 
                                    sourceLang: sourceLang.code === 'auto' ? 'Auto Detect' : sourceLang.code,
                                    isStream: true
                                } 
                            });
                        } catch (err) {
                            console.error(err);
                            setAsrBusy(false);
                        }
                     } : undefined, true);
                } else {
                     showNotification(t('notifications.offlineModelNotReadyRecording'), 'error');
                     setIsRecording(false);
                }
            } else { 
                // Online Multimodal ASR (OpenAI/Gemini)
                handleStartRecording(async (audioBlob) => {
                    setInputText(t('notifications.transcribingApi'));
                    const controller = new AbortController();
                    audioAbortControllerRef.current = controller;
                    try {
                        let transcribedText = '';
                        if (onlineProvider === 'openai') {
                            const langCode = sourceLang.code.split('-')[0];
                            transcribedText = await transcribeAudioOpenAI(audioBlob, langCode, apiKey, openaiApiUrl, controller.signal);
                        } else {
                            const langName = sourceLang.code === 'auto' ? 'Auto Detect' : sourceLang.code;
                            transcribedText = await transcribeAudioGemini(audioBlob, langName, apiKey, textModelName, controller.signal);
                        }
                        setInputText(transcribedText);
                    } catch (err) {
                        if (err instanceof DOMException && err.name === 'AbortError') return;
                        const message = err instanceof Error ? err.message : 'Transcription failed.';
                        showNotification(message, 'error');
                        setInputText('');
                    } finally {
                        audioAbortControllerRef.current = null;
                    }
                });
            }
        }
    }, [isRecording, isAstRecording, showNotification, t, sourceLang, targetLang, isOfflineAsrEnabled, isRealtimeAsrEnabled, asrEngine, webSpeech, isNoiseCancellationEnabled, audioGainValue, isWebSpeechApiEnabled, onlineProvider, apiKey, openaiApiUrl, modelName, isOfflineModeEnabled, offlineModelName, isLoading, isOfflineModelReady, offlineSupportAudio, offlineAudioRealtime, getOrCreateWorker, i18n, isGeminiLiveModel, liveServiceRef]);

    const handleToggleAstRecording = useCallback(() => {
        if (isGeminiLiveModel) {
            if (isAstRecording) {
                liveServiceRef.current?.stop();
                setIsAstRecording(false);
                isReverseTranslateRef.current = false;
            } else {
                if (isRecording) {
                    liveServiceRef.current?.stop();
                    setIsRecording(false);
                }
				accumulatedInputRef.current = '';
                accumulatedTranslatedRef.current = '';
                currentActiveInputRef.current = '';
                currentActiveTranslatedRef.current = '';
                setInputText('');
                setIsAstRecording(true);
                isReverseTranslateRef.current = true;
                setInputText(t('notifications.liveTranslateListeningReverse'));
                const targetLangCode = sourceLang.code === 'auto' ? 'zh-TW' : sourceLang.code;
                liveServiceRef.current?.start(apiKey, targetLangCode, {
                    model: 'gemini-4-live-translate',
                    systemInstruction: `You are a professional real-time speech translator. Translate spoken input naturally and accurately into ${t(sourceLang.name)} (${targetLangCode}). Output ONLY the translation without explanations or conversational filler.`,
                    echoTargetLanguage: true,
                    enableAudioPlayback: false,
                });
            }
            return;
        }

        const isCurrentlyAstRecording = isAstRecording || (!isOfflineAsrEnabled && isWebSpeechApiEnabled && webSpeech.isListening && isReverseTranslateRef.current);

        if (isCurrentlyAstRecording) {
             if (isOfflineAsrEnabled || !isWebSpeechApiEnabled) {
                handleStopRecording();
            } else {
                webSpeech.stopRecognition();
            }
        } else {
            if (isRecording) handleStopRecording();
            if (targetLang.code === 'auto') {
                showNotification(t('notifications.astSelectLanguage'), 'info');
                return;
            }
            
            setInputText('');
            setTranslatedText('');
            setIsAstRecording(true);
            isReverseTranslateRef.current = true;
            
            if (isOfflineAsrEnabled) {
                 handleStartRecording(async (_audioBlob, rawSamples) => {
                    if (!isRealtimeAsrEnabled) {
                        setInputText(t('notifications.transcribing'));
                    }
                    setIsTranscribing(true);
                    try {
                        const audioData = (rawSamples && rawSamples.length > 0)
                            ? rawSamples
                            : await processAudioForTranscription(_audioBlob, { noiseSuppression: false, gain: 1.0 });
                        if (asrWorkerRef.current) {
                            asrWorkerRef.current.postMessage({ 
                                type: 'transcribe', 
                                payload: { 
                                    audio: audioData, 
                                    asrLanguage: targetLang.asrCode,
                                    promptLanguage: targetLang.code,
                                    isFinal: true
                                } 
                            });
                        } else {
                            throw new Error('ASR Worker is not initialized.');
                        }
                    } catch (err) {
                        console.error(err);
                        setTranslatedText('');
                        setIsTranscribing(false);
                        isReverseTranslateRef.current = false;
                        const message = err instanceof Error ? err.message : 'Transcription failed.';
                        showNotification(message, 'error');
                    }
                }, isRealtimeAsrEnabled ? async (_audioBlob, rawSamples) => {
                    if (isAsrProcessingRef.current) return;
                    try {
                        setAsrBusy(true);
                        const audioData = (rawSamples && rawSamples.length > 0)
                            ? rawSamples
                            : await processAudioForTranscription(_audioBlob, { noiseSuppression: false, gain: 1.0 });
                        const minSamples = asrEngine === 'nemotron' ? 4800 : 8000;
                        if (audioData.length < minSamples) {
                            setAsrBusy(false);
                            return;
                        }
                        if (asrWorkerRef.current) {
                            asrWorkerRef.current.postMessage(
                                { 
                                    type: 'transcribe', 
                                    payload: { 
                                        audio: audioData, 
                                        asrLanguage: targetLang.asrCode,
                                        promptLanguage: targetLang.code,
                                        isFinal: false
                                    } 
                                },
                                [audioData.buffer]
                            );
                        } else {
                            setAsrBusy(false);
                        }
                    } catch (err) {
                        console.error(err);
                        setAsrBusy(false);
                    }
                } : undefined, undefined, true);
            } else if (isWebSpeechApiEnabled) {
                webSpeech.startRecognition(targetLang.code);
            } else if (isOfflineModeEnabled && offlineSupportAudio) {
                 const isGemma4LiteRtModel =
                     !OFFLINE_MODELS_TS.some(m => m.value === offlineModelName) &&
                     offlineModelName.toLowerCase().includes('gemma-4');
                 if (isOfflineModelReady) {
                    if (isGemma4LiteRtModel) {
                        setIsAwaitingAstTranslation(false);
                        setIsLoading(true);
                    } else {
                        setIsAwaitingAstTranslation(true);
                    }
                    setInputText(t('notifications.transcribing'));
                    setIsTranscribing(true);
                    handleStartRecording(async (audioBlob, rawSamples) => {
                       const pcmWavBlob = (rawSamples && rawSamples.length > 0)
                           ? float32SamplesToWavBlob(rawSamples, 16000)
                           : audioBlob;
                       
                       const worker = getOrCreateWorker();
                       worker.postMessage({ 
                           type: 'transcribe', 
                           payload: { 
                               audioData: pcmWavBlob, 
                               sourceLang: targetLang.code,
                               ...(isGemma4LiteRtModel ? {
                                   targetLang: sourceLang.code === 'auto' ? 'zh-TW' : sourceLang.code,
                                   useNativeAst: true,
                                   isReverse: true,
                               } : {}),
                               isStream: false
                           } 
                       });
                    }, undefined, offlineAudioRealtime ? async (_audioBlob, rawSamples) => {
                       if (isAsrProcessingRef.current || !rawSamples) return;
                       try {
                           setAsrBusy(true);
                           const newAudioData = rawSamples.subarray(lastProcessedSampleIndexRef.current);
                           lastProcessedSampleIndexRef.current = rawSamples.length;

                           if (newAudioData.length === 0) {
                               setAsrBusy(false);
                               return;
                           }

                           const pcmWavBlob = float32SamplesToWavBlob(newAudioData, 16000);
                           const worker = getOrCreateWorker();
                           worker.postMessage({ 
                               type: 'transcribe', 
                               payload: { 
                                   audioData: pcmWavBlob, 
                                   sourceLang: targetLang.code,
                                   isStream: true
                               } 
                           });
                       } catch (err) {
                           console.error(err);
                           setAsrBusy(false);
                       }
                    } : undefined, true);
               } else {
                    showNotification(t('notifications.offlineModelNotReadyRecording'), 'error');
                    setIsAstRecording(false);
                    isReverseTranslateRef.current = false;
               }
            } else {
                 handleStartRecording(async (audioBlob) => {
                    setInputText(t('notifications.transcribingApi'));
                    const controller = new AbortController();
                    audioAbortControllerRef.current = controller;
                    try {
                        let transcribedText = '';
                        if (onlineProvider === 'openai') {
                            const langCode = targetLang.code.split('-')[0];
                            transcribedText = await transcribeAudioOpenAI(audioBlob, langCode, apiKey, openaiApiUrl, controller.signal);
                        } else {
                            const langName = targetLang.code;
                            transcribedText = await transcribeAudioGemini(audioBlob, langName, apiKey, textModelName, controller.signal);
                        }
                        setInputText(transcribedText);
                        if (transcribedText.trim()) {
                            performReverseTranslate(transcribedText);
                        }
                    } catch (err) {
                        if (err instanceof DOMException && err.name === 'AbortError') return;
                        const message = err instanceof Error ? err.message : 'Transcription failed.';
                        showNotification(message, 'error');
                        setInputText('');
                    } finally {
                        audioAbortControllerRef.current = null;
                        isReverseTranslateRef.current = false;
                    }
                });
            }
        }
    }, [isAstRecording, isRecording, sourceLang, targetLang, showNotification, t, isOfflineAsrEnabled, isRealtimeAsrEnabled, asrEngine, webSpeech, isNoiseCancellationEnabled, audioGainValue, isWebSpeechApiEnabled, onlineProvider, apiKey, openaiApiUrl, modelName, isOfflineModeEnabled, offlineModelName, isLoading, offlineSupportAudio, offlineAudioRealtime, isOfflineModelReady, getOrCreateWorker, performReverseTranslate, i18n, isGeminiLiveModel, liveServiceRef]);

    const handleImageCaptured = useCallback(async (imageDataUrl: string, enableLens: boolean = true) => {
        //console.log('[App] handleImageCaptured triggered. OCR Status:', ocrEngineStatus, 'enableLens:', enableLens);
        setIsCameraOpen(false);

        // Transition immediately to LensOverlayModal with scanning animation when Lens is requested!
        if (enableLens) {
            setLensResult({
                sourceText: '',
                translatedText: '',
                blocks: [],
                imageUrl: imageDataUrl
            });
            setIsLensLoading(true);
            setIsLensModalOpen(true);
        } else {
            setIsLoading(true);
            setInputText(t('notifications.processingImage'));
        }
    
        // Await two animation frames AND a short timeout to securely flush the React unmount 
        // before starting heavy worker tasks (WebGPU compilation might freeze GPU/UI threads)
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        await new Promise(resolve => setTimeout(resolve, 50));

        try {
            // Check if we should use local OCR + Offline LLM (Gemma-4 via @litert-lm/core)
            const shouldUseLocalOcr = isOfflineModeEnabled || !isOnline;

            if (shouldUseLocalOcr) {
                // If offline mode is active, image input is enabled (>0), and not in AR Lens overlay mode:
                // bypass PaddleOCR completely and send image directly to Gemma-4 on-device multimodal!
                if (isOfflineModeEnabled && offlineMaxNumImages > 0 && !enableLens) {
                    if (isOfflineModelReady) {
                        try {
                            const res = await fetch(imageDataUrl);
                            const blob = await res.blob();
                            const imageBitmap = await createImageBitmap(blob);
                            const worker = getOrCreateWorker();
                            worker.postMessage({
                                type: 'extractText',
                                payload: { imageBitmap }
                            }, [imageBitmap]);
                            return;
                        } catch (err) {
                            console.error('Error preparing image for Gemma-4:', err);
                            const msg = err instanceof Error ? err.message : 'Failed to prepare image for on-device multimodal model.';
                            showNotification(msg, 'error');
                            setIsLoading(false);
                            return;
                        }
                    } else {
                        showNotification(t('notifications.offlineModelNotReadyRecording'), 'error');
                        setIsLoading(false);
                        return;
                    }
                }

                if (ocrEngineStatus !== 'ready') {
                    if (ocrEngineStatus === 'uninitialized') {
                        const ocrModelConfig = { key: selectedOcrModel, ...OCR_MODELS[selectedOcrModel].paths };
                        initializeOcr(ocrModelConfig);
                        showNotification('OCR 引擎載入中，請稍候重試...', 'info');
                    } else if (ocrEngineStatus === 'initializing') {
                        showNotification('OCR 引擎初始化中，請稍候...', 'info');
                    } else {
                        showNotification('OCR 引擎狀態異常，請至設定中檢查 OCR 模型。', 'error');
                    }
                    setIsLensLoading(false);
                    setIsLensModalOpen(false);
                    setIsLoading(false);
                    return;
                }

                const image = new Image();
                image.src = imageDataUrl;
                await new Promise<void>((resolve, reject) => {
                    image.onload = () => resolve();
                    image.onerror = (e) => reject(e);
                });

                const recognitionData = await recognize(image, (chunk: string) => {
                    if (!enableLens) {
                        setInputText(prev => {
                            const trimmedChunk = chunk.trim();
                            if (!trimmedChunk) return prev;
                            if (prev === t('notifications.processingImage') || prev === '') {
                                return trimmedChunk + '\n';
                            }
                            return prev + trimmedChunk + '\n';
                        });
                    }
                });

                if (!recognitionData) {
                    throw new Error('OCR recognition returned no data.');
                }

                if (enableLens) {
                    const imgW = image.naturalWidth || image.width;
                    const imgH = image.naturalHeight || image.height;
                    const rawBlocks = convertOcrToLensBlocks(recognitionData.result, imgW, imgH);

                    if (rawBlocks.length === 0) {
                        showNotification(t('notifications.noTextInImage'), 'info');
                        setIsLensLoading(false);
                        setIsLensModalOpen(false);
                        setInputText('');
                        return;
                    }

                    if (isOfflineModelReady) {
                        const targetLangPrompt = getLanguagePromptDescription(targetLang.code);
                        const sourceLangPrompt = sourceLang.code === 'auto' ? 'Auto Detect' : getLanguagePromptDescription(sourceLang.code);
                        const worker = getOrCreateWorker();

                        const offlineLensRes = await translateOfflineLensBlocks(
                            rawBlocks,
                            sourceLangPrompt,
                            targetLangPrompt,
                            worker
                        );

                        setLensResult({
                            sourceText: offlineLensRes.sourceText,
                            translatedText: offlineLensRes.translatedText,
                            blocks: offlineLensRes.blocks,
                            imageUrl: imageDataUrl
                        });
                        setIsLensLoading(false);

                        setInputText(offlineLensRes.sourceText);
                        setTranslatedText(offlineLensRes.translatedText);

                        if (offlineLensRes.sourceText.trim() || offlineLensRes.translatedText.trim()) {
                            const newHistoryItem: TranslationHistoryItem = {
                                id: Date.now(),
                                inputText: offlineLensRes.sourceText,
                                translatedText: offlineLensRes.translatedText,
                                sourceLang,
                                targetLang
                            };
                            setHistory(prevHistory => {
                                const updatedHistory = [newHistoryItem, ...prevHistory].slice(0, 50);
                                localStorage.setItem('translation-history', JSON.stringify(updatedHistory));
                                return updatedHistory;
                            });
                        }
                    } else {
                        // Offline LLM (Gemma-4) not ready; show OCR boxes with original text and notify user
                        const fullSource = rawBlocks.map(b => b.sourceText).join('\n\n');
                        setLensResult({
                            sourceText: fullSource,
                            translatedText: '',
                            blocks: rawBlocks.map(b => ({ ...b, translatedText: b.sourceText })),
                            imageUrl: imageDataUrl
                        });
                        setIsLensLoading(false);
                        setInputText(fullSource);
                        showNotification(t('notifications.offlineModelNotReadyRecording'), 'info');
                    }
                    return;
                }

                // If enableLens is false: plain text translation
                const extractedText = processOcrResult(recognitionData.result);
                setInputText(extractedText);

                if (extractedText.trim()) {
                    await performTranslate(extractedText);
                } else {
                    showNotification(t('notifications.noTextInImage'), 'info');
                    setInputText('');
                    setIsLoading(false);
                }
                return;
            }

            // Online Mode (Gemini / OpenAI API)
            if (!isOnline) throw new Error(t('notifications.offlineImageTranslateError'));
            
            const targetLangPrompt = getLanguagePromptDescription(targetLang.code);
            const sourceLangPrompt = sourceLang.code === 'auto' ? 'Auto Detect' : getLanguagePromptDescription(sourceLang.code);
            const openaiOcrFallback = {
                ocrStatus: ocrEngineStatus,
                recognize,
                initializeOcr: () => {
                    const ocrModelConfig = { key: selectedOcrModel, ...OCR_MODELS[selectedOcrModel].paths };
                    initializeOcr(ocrModelConfig);
                },
                sourceLang: sourceLangPrompt,
                onFallbackNotice: () => {
                    showNotification(t('notifications.visionFallbackToPaddleOcr'), 'info');
                },
                onOcrTextReady: (extractedText: string) => {
                    setInputText(extractedText);
                    if (!enableLens) {
                        setTranslatedText('');
                    }
                },
                onTranslationChunk: (accumulatedTranslated: string) => {
                    if (!enableLens) {
                        setTranslatedText(accumulatedTranslated);
                    }
                }
            };

            let fullSource = '';
            let fullTranslated = '';
            let lensBlocks: ImageLensResult['blocks'] = [];

            if (enableLens) {
                let lensRes: ImageLensResult;
                if (onlineProvider === 'openai') {
                    if (!apiKey) throw new Error("OpenAI API Key is not set.");
                    if (!openaiApiUrl) throw new Error("OpenAI API URL is not set.");
                    lensRes = await translateImageWithLensOpenAI(imageDataUrl, targetLangPrompt, apiKey, textModelName, openaiApiUrl, openaiOcrFallback);
                } else {
                    if (!apiKey) throw new Error("Gemini API Key is not set.");
                    lensRes = await translateImageWithLensGemini(imageDataUrl, targetLangPrompt, apiKey, textModelName);
                }
                fullSource = lensRes.sourceText;
                fullTranslated = lensRes.translatedText;
                lensBlocks = lensRes.blocks || [];

                setLensResult({
                    sourceText: fullSource,
                    translatedText: fullTranslated,
                    blocks: lensBlocks,
                    imageUrl: imageDataUrl
                });
                setIsLensLoading(false);
            } else {
                let result: { sourceText: string, translatedText: string };
                if (onlineProvider === 'openai') {
                    if (!apiKey) throw new Error("OpenAI API Key is not set.");
                    if (!openaiApiUrl) throw new Error("OpenAI API URL is not set.");
                    result = await translateImageOpenAI(imageDataUrl, targetLangPrompt, apiKey, textModelName, openaiApiUrl, openaiOcrFallback);
                } else {
                    if (!apiKey) throw new Error("Gemini API Key is not set.");
                    result = await translateImageGemini(imageDataUrl, targetLangPrompt, apiKey, textModelName);
                }
                fullSource = result.sourceText;
                fullTranslated = result.translatedText;
            }
            
            setInputText(fullSource);
            setTranslatedText(fullTranslated);

            if (fullSource.trim() || fullTranslated.trim()) {
                const newHistoryItem: TranslationHistoryItem = {
                    id: Date.now(), inputText: fullSource, translatedText: fullTranslated, sourceLang, targetLang,
                };
                setHistory(prevHistory => {
                    const updatedHistory = [newHistoryItem, ...prevHistory].slice(0, 50);
                    localStorage.setItem('translation-history', JSON.stringify(updatedHistory));
                    return updatedHistory;
                });
            }
            setIsLoading(false);
        } catch (err) {
            const errorMessage = err instanceof Error ? err.message : 'An unknown error occurred.';
            showNotification(t('notifications.imageProcessingFailed', { errorMessage }), 'error');
            setInputText(''); 
            setIsLoading(false);
            setIsLensLoading(false);
            setIsLensModalOpen(false);
        }
    }, [
        isOfflineModeEnabled,
        isOfflineModelReady,
        offlineMaxNumImages,
        isOnline,
        apiKey,
        modelName,
        textModelName,
        targetLang,
        sourceLang,
        showNotification,
        onlineProvider,
        openaiApiUrl,
        t,
        i18n,
        getOrCreateWorker,
        ocrEngineStatus,
        recognize,
        performTranslate,
        selectedOcrModel,
        initializeOcr
    ]);

    const handleSaveSettings = (
        newApiKey: string, 
        newModelName: string, 
        newHfApiKey: string, 
        newOfflineModel: string,
        newAsrModelId: string, 
        isOfflineEnabled: boolean,
        newIsOfflineAsrEnabled: boolean,
        newIsRealtimeAsrEnabled: boolean,
        newIsWebSpeechApiEnabled: boolean,
        newOnlineProvider: string,
        newOpenaiApiUrl: string,
        newIsTtsEnabled: boolean,
        newTtsVoiceURI: string,
        newTtsRate: number,
        newTtsPitch: number,
        newIsTwoStepJpCn: boolean,
        newOfflineMaxTokens: number,
        newOfflineTopK: number,
        newOfflineTemperature: number,
        newOfflineRandomSeed: number,
        newOfflineSupportAudio: boolean,
        newOfflineAudioRealtime: boolean,
        newOfflineMaxNumImages: number,
        newIsNoiseCancellationEnabled: boolean,
        newAudioGainValue: number,
        newSelectedOcrModel: keyof typeof OCR_MODELS,
        newIsOcrAutoInitEnabled: boolean,
        newAsrEngine: AsrEngineType,
        newAsrProfile: NemotronProfile,
        newAsrBeamWidth: NemotronBeamWidth
    ) => {
        setApiKey(newApiKey);
        setModelName(newModelName);
        setOnlineProvider(newOnlineProvider);
        setOpenaiApiUrl(newOpenaiApiUrl);
        setHuggingFaceApiKey(newHfApiKey);
        setOfflineModelName(newOfflineModel);
        setAsrModelId(newAsrModelId);
        setAsrEngine(newAsrEngine);
        setAsrProfile(newAsrProfile);
        setAsrBeamWidth(newAsrBeamWidth);
        setIsOfflineModeEnabled(isOfflineEnabled);
        setIsOfflineAsrEnabled(newIsOfflineAsrEnabled);
        setIsRealtimeAsrEnabled(newIsRealtimeAsrEnabled);
        setIsWebSpeechApiEnabled(newIsWebSpeechApiEnabled);
        setIsTwoStepJpCn(newIsTwoStepJpCn);
        setIsOfflineTtsEnabled(newIsTtsEnabled);
        setOfflineTtsVoiceURI(newTtsVoiceURI);
        setOfflineTtsRate(newTtsRate);
        setOfflineTtsPitch(newTtsPitch);
        setOfflineMaxTokens(newOfflineMaxTokens);
        setOfflineTopK(newOfflineTopK);
        setOfflineTemperature(newOfflineTemperature);
        setOfflineRandomSeed(newOfflineRandomSeed);
        setOfflineSupportAudio(newOfflineSupportAudio);
        setOfflineAudioRealtime(newOfflineAudioRealtime);
        setOfflineMaxNumImages(newOfflineMaxNumImages);
        setIsNoiseCancellationEnabled(newIsNoiseCancellationEnabled);
        setAudioGainValue(newAudioGainValue);
        setSelectedOcrModel(newSelectedOcrModel);
        setIsOcrAutoInitEnabled(newIsOcrAutoInitEnabled);
        
        localStorage.setItem('api-key', newApiKey);
        localStorage.setItem('model-name', newModelName);
        localStorage.setItem('online-provider', newOnlineProvider);
        localStorage.setItem('openai-api-url', newOpenaiApiUrl);
        localStorage.setItem('hf-api-key', newHfApiKey);
        localStorage.setItem('offline-model-name', newOfflineModel);
        localStorage.setItem('asr-model-id', newAsrModelId);
        localStorage.setItem('offline-mode-enabled', JSON.stringify(isOfflineEnabled));
        localStorage.setItem('is-offline-asr-enabled', JSON.stringify(newIsOfflineAsrEnabled));
        localStorage.setItem('is-realtime-asr-enabled', JSON.stringify(newIsRealtimeAsrEnabled));
        localStorage.setItem('is-web-speech-api-enabled', JSON.stringify(newIsWebSpeechApiEnabled));
        localStorage.setItem('is-two-step-jp-cn-enabled', JSON.stringify(newIsTwoStepJpCn));
        localStorage.setItem('tts-enabled', JSON.stringify(newIsTtsEnabled));
        localStorage.setItem('tts-voice-uri', newTtsVoiceURI);
        localStorage.setItem('tts-rate', JSON.stringify(newTtsRate));
        localStorage.setItem('tts-pitch', JSON.stringify(newTtsPitch));
        localStorage.setItem('offline-max-tokens', JSON.stringify(newOfflineMaxTokens));
        localStorage.setItem('offline-top-k', JSON.stringify(newOfflineTopK));
        localStorage.setItem('offline-temperature', JSON.stringify(newOfflineTemperature));
        localStorage.setItem('offline-random-seed', JSON.stringify(newOfflineRandomSeed));
        localStorage.setItem('offline-support-audio', JSON.stringify(newOfflineSupportAudio));
        localStorage.setItem('offline-audio-realtime', JSON.stringify(newOfflineAudioRealtime));
        localStorage.setItem('offline-max-num-images', JSON.stringify(newOfflineMaxNumImages));
        localStorage.setItem('is-noise-cancellation-enabled', JSON.stringify(newIsNoiseCancellationEnabled));
        localStorage.setItem('audio-gain-value', JSON.stringify(newAudioGainValue));
        localStorage.setItem('selected-ocr-model', newSelectedOcrModel);
        localStorage.setItem('is-ocr-auto-init-enabled', JSON.stringify(newIsOcrAutoInitEnabled));
        localStorage.setItem('asr-engine', newAsrEngine);
        localStorage.setItem('asr-profile', newAsrProfile);
        localStorage.setItem('asr-beam-width', JSON.stringify(newAsrBeamWidth));

        if (newAsrEngine === 'nemotron' && asrWorkerRef.current) {
            if (newAsrProfile !== asrProfile || newAsrBeamWidth !== asrBeamWidth) {
                setIsAsrInitializing(true);
                asrWorkerRef.current.postMessage({ type: 'load', payload: { asrProfile: newAsrProfile, asrBeamWidth: newAsrBeamWidth } });
            }
        }
    };

    const handleSelectHistory = (item: TranslationHistoryItem) => {
        setInputText(item.inputText);
        setTranslatedText(item.translatedText);
        setSourceLang(item.sourceLang);
        setTargetLang(item.targetLang);
        setIsHistoryOpen(false);
    };

    const handleClearHistory = () => {
        setHistory([]);
        localStorage.removeItem('translation-history');
    };

    const updateProgress = useCallback((modelName: string, progress: DownloadProgress) => {
        setDownloadProgress(prev => ({ ...prev, [modelName]: progress }));
    }, []);

    const handleStartDownload = useCallback((modelName: string, url: string, isTSModel?: boolean, dtype?: string | Record<string, string>) => {
        if (isTSModel && dtype) {
            downloadManager.startTSModelDownload(modelName, dtype, huggingFaceApiKey, (p) => updateProgress(modelName, p))
                .catch((err: any) => {
                    const message = err?.message || 'Download failed';
                    showNotification(message, 'error');
                });
        } else {
            downloadManager.startDownload(modelName, url, huggingFaceApiKey, (p) => updateProgress(modelName, p));
        }
    }, [huggingFaceApiKey, updateProgress, showNotification]);

    const handleResumeDownload = useCallback((modelName: string, url: string, isTSModel?: boolean, dtype?: string | Record<string, string>) => {
        if (isTSModel && dtype) {
             downloadManager.startTSModelDownload(modelName, dtype, huggingFaceApiKey, (p) => updateProgress(modelName, p))
                .catch((err: any) => {
                    const message = err?.message || 'Download failed';
                    showNotification(message, 'error');
                });
        } else {
             downloadManager.resumeDownload(modelName, url, huggingFaceApiKey, (p) => updateProgress(modelName, p));
        }
    }, [huggingFaceApiKey, updateProgress, showNotification]);
    
    const handlePauseDownload = useCallback((modelName: string) => {
        downloadManager.pauseDownload(modelName);
    }, []);

    const handleDeleteModel = useCallback(async (modelName: string) => {
        await downloadManager.deleteModel(modelName);
        updateProgress(modelName, { downloaded: 0, total: 0, percent: 0, status: 'not_started' });
    }, [updateProgress]);

    const handleDownloadAsrModel = useCallback(async (modelId: string) => {
        if (isAsrInitializing || !asrWorkerRef.current) return;
        
        setIsAsrInitializing(true);
        setAsrLoadingProgress({ file: '', progress: 0 });

        if (modelId === 'nemotron') {
            asrWorkerRef.current.postMessage({
                type: 'load',
                payload: { asrProfile, asrBeamWidth }
            });
            return;
        }

        if (modelId === 'qwen3') {
            asrWorkerRef.current.postMessage({
                type: 'load',
                payload: {}
            });
            return;
        }

        const model = ASR_MODELS.find(m => m.id === modelId);
        if (!model) {
            showNotification(`ASR model ${modelId} not found.`, 'error');
            setIsAsrInitializing(false);
            return;
        }
        
        asrWorkerRef.current.postMessage({
            type: 'load',
            payload: { modelId: model.id, quantization: model.quantization }
        });
    }, [isAsrInitializing, showNotification, asrProfile, asrBeamWidth]);

    const handleClearAsrCache = useCallback(async () => {
        try {
            if (asrWorkerRef.current) {
                asrWorkerRef.current.terminate();
                asrWorkerRef.current = null;
            }
            setIsAsrInitialized(false);
            await clearAsrCache();
            checkAllAsrCacheStatus().then(setAsrModelsCacheStatus);
            showNotification(t('notifications.asrModelDeleted'), 'success');
        } catch (err) {
            const message = err instanceof Error ? err.message : 'Unknown error';
            showNotification(message, 'error');
        }
    }, [checkAllAsrCacheStatus, showNotification, t]);

    return (
        <div className="bg-slate-100 h-full flex flex-col">
             <div className="w-full h-full max-w-6xl mx-auto flex-grow flex flex-col landscape:flex-row p-2 landscape:p-4 gap-4">
                <main className="flex-1 landscape:h-full flex flex-col min-h-0 min-w-0">
                     <TranslationOutput
                        translatedText={translatedText}
                        targetLang={targetLang}
                        setTargetLang={setTargetLang}
                        isLoading={isLoading}
                        onSpeak={handleSpeak}
                        onExpandText={() => setIsExpandedTextOpen(true)}
                        onOpenHistory={() => setIsHistoryOpen(true)}
                        onClearText={() => setTranslatedText('')}
                        isOfflineModeEnabled={isOfflineModeEnabled}
                        isOfflineModelInitializing={isOfflineModelInitializing}
                        isOfflineModelReady={isOfflineModelReady}
                        offlineModelName={offlineModelName}
                        isSpeaking={isSpeaking}
                        speakingGender={speakingGender}
                        onlineProvider={onlineProvider}
                        isOfflineTtsEnabled={isOfflineTtsEnabled}
                        isAstRecording={isAstRecording}
                        onToggleAstRecording={handleToggleAstRecording}
                        recordingCountdown={recordingCountdown}
                     />
                </main>
    
                <div className="flex-1 landscape:h-full flex flex-col min-h-0 min-w-0">
                    <TranslationInput
                        inputText={inputText}
                        setInputText={setInputText}
                        sourceLang={sourceLang}
                        setSourceLang={setSourceLang}
                        isLoading={isLoading || isOfflineModelInitializing || isAsrInitializing || ocrEngineStatus === 'initializing' || isTranscribing}
                        onTranslate={handleTranslate}
                        onCancel={handleCancelTranslation}
                        isRecording={isRecording}
                        onToggleRecording={handleToggleRecording}
                        onOpenCamera={() => setIsCameraOpen(true)}
                        onOpenSettings={() => setIsSettingsOpen(true)}
                        onOpenConversation={() => {
                            stopAllRecordings();
                            setIsConversationOpen(true);
                        }}
                        showConversationButton={isGeminiLiveModel}
                        onSwapLanguages={handleSwapLanguages}
                        isOnline={isOnline}
                        isOfflineModeEnabled={isOfflineModeEnabled}
                        isOfflineModelReady={isOfflineModelReady}
                        recordingCountdown={recordingCountdown}
                    />
                </div>
            </div>
            
            {notification && (
                <div 
                    className={`fixed top-5 left-1/2 -translate-x-1/2 px-4 py-3 rounded z-20 shadow-lg text-white ${
                        notification.type === 'error' ? 'bg-red-500' : notification.type === 'success' ? 'bg-green-500' : 'bg-blue-500'
                    }`} 
                    role="alert"
                >
                    {notification.message}
                </div>
            )}

            <PwaUpdatePrompt />

            {isCameraOpen && <CameraView onClose={() => setIsCameraOpen(false)} onImageCaptured={handleImageCaptured} imageFormat={(!isOfflineModeEnabled && onlineProvider === 'openai') ? 'image/jpeg' : 'image/webp'} />}

            {isConversationOpen && (
                <ConversationModal
                    isOpen={isConversationOpen}
                    onClose={() => setIsConversationOpen(false)}
                    apiKey={apiKey}
                    initialLangA={sourceLang}
                    initialLangB={targetLang}
                    onSpeakText={(text, langCode) => {
                        if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
                            window.speechSynthesis.cancel();
                            const utterance = new SpeechSynthesisUtterance(text);
                            utterance.lang = normalizeWebSpeechLang(langCode);
                            window.speechSynthesis.speak(utterance);
                        }
                    }}
                    onShowNotification={showNotification}
                />
            )}
            
            {isSettingsOpen && (
                <SettingsModal 
                    isOpen={isSettingsOpen}
                    onClose={() => setIsSettingsOpen(false)}
                    onSave={handleSaveSettings}
                    currentApiKey={apiKey}
                    currentModelName={modelName}
                    currentOnlineProvider={onlineProvider}
                    currentOpenaiApiUrl={openaiApiUrl}
                    currentHuggingFaceApiKey={huggingFaceApiKey}
                    currentOfflineModelName={offlineModelName}
                    currentIsOfflineModeEnabled={isOfflineModeEnabled}
                    currentIsTwoStepJpCnEnabled={isTwoStepJpCn}
                    downloadProgress={downloadProgress}
                    onStartDownload={handleStartDownload}
                    onResumeDownload={handleResumeDownload}
                    onPauseDownload={handlePauseDownload}
                    onDeleteModel={handleDeleteModel}
                    isOfflineModelInitializing={isOfflineModelInitializing}
                    voices={voices}
                    targetLang={targetLang}
                    currentIsOfflineTtsEnabled={isOfflineTtsEnabled}
                    currentOfflineTtsVoiceURI={offlineTtsVoiceURI}
                    currentOfflineTtsRate={offlineTtsRate}
                    currentOfflineTtsPitch={offlineTtsPitch}
                    currentOfflineMaxTokens={offlineMaxTokens}
                    currentOfflineTopK={offlineTopK}
                    currentOfflineTemperature={offlineTemperature}
                    currentOfflineRandomSeed={offlineRandomSeed}
                    currentOfflineSupportAudio={offlineSupportAudio}
                    currentOfflineAudioRealtime={offlineAudioRealtime}
                    currentOfflineMaxNumImages={offlineMaxNumImages}
                    // ASR Props
                    currentIsOfflineAsrEnabled={isOfflineAsrEnabled}
                    currentIsRealtimeAsrEnabled={isRealtimeAsrEnabled}
                    currentIsWebSpeechApiEnabled={isWebSpeechApiEnabled}
                    currentAsrModelId={asrModelId}
                    currentAsrEngine={asrEngine}
                    currentAsrProfile={asrProfile}
                    currentAsrBeamWidth={asrBeamWidth}
                    currentIsNoiseCancellationEnabled={isNoiseCancellationEnabled}
                    currentAudioGainValue={audioGainValue}
                    asrModelsCacheStatus={asrModelsCacheStatus}
                    isAsrInitializing={isAsrInitializing}
                    asrLoadingProgress={asrLoadingProgress}
                    onDownloadAsrModel={handleDownloadAsrModel}
                    onClearAsrCache={handleClearAsrCache}
                    // OCR Props
                    ocrEngineStatus={ocrEngineStatus}
                    ocrEngineError={ocrEngineError}
                    onInitializeOcr={initializeOcr}
                    onClearOcrModel={async (modelKey) => {
                        await deleteOcrModelCache(modelKey);
                        showNotification(t('notifications.modelDeleted', { defaultValue: 'Model deleted successfully' }), 'success');
                    }}
                    onOcrModelChange={(model) => {
                        setSelectedOcrModel(model);
                        localStorage.setItem('selected-ocr-model', model);
                    }}
                    currentSelectedOcrModel={selectedOcrModel}
                    currentIsOcrAutoInitEnabled={isOcrAutoInitEnabled}
                    onClearSettings={() => {
                        setSourceLang(LANGUAGES[0]);
                        setTargetLang(LANGUAGES[6]);
                        localStorage.removeItem('source-lang');
                        localStorage.removeItem('target-lang');
                    }}
                />
            )}

            <HistoryModal
                isOpen={isHistoryOpen}
                onClose={() => setIsHistoryOpen(false)}
                history={history}
                onSelectHistory={handleSelectHistory}
                onClearHistory={handleClearHistory}
            />

            <ExpandedTextModal
                isOpen={isExpandedTextOpen}
                onClose={() => setIsExpandedTextOpen(false)}
                text={translatedText}
            />

            <LensOverlayModal
                isOpen={isLensModalOpen}
                onClose={() => {
                    setIsLensModalOpen(false);
                    setIsLensLoading(false);
                    setLensResult(null);
                }}
                onCaptureAgain={() => {
                    setIsLensModalOpen(false);
                    setIsLensLoading(false);
                    setLensResult(null);
                    setIsCameraOpen(true);
                }}
                lensResult={lensResult}
                isLoading={isLensLoading}
                onSpeak={(text) => {
                    if (!text || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
                    window.speechSynthesis.cancel();
                    const utterance = new SpeechSynthesisUtterance(text);
                    utterance.lang = normalizeWebSpeechLang(targetLang.code);
                    window.speechSynthesis.speak(utterance);
                }}
            />
        </div>
    );
};

export default App;
