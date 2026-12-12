import React, { useState, useRef, useEffect, useCallback } from 'react';
import { useTranslation } from 'react-i18next';
import {
    X,
    Mic,
    Square,
    ArrowLeftRight,
    Volume2,
    VolumeX,
    FlipVertical2,
    Trash2,
    ChevronDown,
    ChevronUp,
    Copy,
    Sparkles,
    RefreshCw
} from 'lucide-react';
import type { Language } from '../types';
import { LANGUAGES } from '../constants';
import { GeminiLiveService, resolveLiveTranslateLanguageCode, type GeminiLiveModel } from '../services/geminiLiveService';
import LanguageSelector from './LanguageSelector';

interface ConversationTurn {
    id: number;
    originalText: string;
    translatedText: string;
    directionLabel: string;
    speakerSide?: 'A' | 'B';
    timestamp: number;
}

interface ConversationModalProps {
    isOpen: boolean;
    onClose: () => void;
    apiKey: string;
    initialLangA: Language;
    initialLangB: Language;
    onSpeakText?: (text: string, langCode: string) => void;
    onShowNotification: (message: string, type: 'success' | 'error' | 'info') => void;
}

const SELECTABLE_LANGUAGES = LANGUAGES.filter(l => l.code !== 'auto');

const ConversationModal: React.FC<ConversationModalProps> = ({
    isOpen,
    onClose,
    apiKey,
    initialLangA,
    initialLangB,
    onSpeakText,
    onShowNotification,
}) => {
    const { t } = useTranslation();

    const [langA, setLangA] = useState<Language>(() =>
        initialLangA.code === 'auto'
            ? (SELECTABLE_LANGUAGES.find(l => l.code === 'zh-TW') || SELECTABLE_LANGUAGES[0])
            : initialLangA
    );
    const [langB, setLangB] = useState<Language>(() =>
        initialLangB.code === 'auto'
            ? (SELECTABLE_LANGUAGES.find(l => l.code === 'ja-JP') || SELECTABLE_LANGUAGES[1])
            : initialLangB
    );

    const [isFaceToFace, setIsFaceToFace] = useState(false);
    const [isTextOnly, setIsTextOnly] = useState(false);
    const [engineModel, setEngineModel] = useState<GeminiLiveModel>('gemini-4-live-translate');
    const [isListening, setIsListening] = useState(false);
    const [liveStatus, setLiveStatus] = useState<'disconnected' | 'connecting' | 'connected' | 'listening'>('disconnected');
    const [isModelSpeaking, setIsModelSpeaking] = useState(false);

    const [turns, setTurns] = useState<ConversationTurn[]>([]);
    const [activeInput, setActiveInput] = useState('');
    const [activeOutput, setActiveOutput] = useState('');
    const [expandedOriginalIds, setExpandedOriginalIds] = useState<Record<number, boolean>>({});

    const liveServiceRef = useRef<GeminiLiveService | null>(null);
    const activeInputRef = useRef('');
    const activeOutputRef = useRef('');
    const stagingInputRef = useRef('');
    const stagingOutputRef = useRef('');
    const isSubTurnStagingRef = useRef(false);
    const hasOutputTranscriptionRef = useRef(false);
    const commitTimerRef = useRef<number | null>(null);
    const isModelSpeakingRef = useRef(false);
    const hasAttemptedFallbackRef = useRef(false);
    const scrollEndRef = useRef<HTMLDivElement | null>(null);
    const engineModelRef = useRef<GeminiLiveModel>(engineModel);
    const isTextOnlyRef = useRef(isTextOnly);
    const langARef = useRef(langA);
    const langBRef = useRef(langB);

    useEffect(() => { engineModelRef.current = engineModel; }, [engineModel]);
    useEffect(() => { isTextOnlyRef.current = isTextOnly; }, [isTextOnly]);
    useEffect(() => { langARef.current = langA; }, [langA]);
    useEffect(() => { langBRef.current = langB; }, [langB]);

    const clearCommitTimer = useCallback(() => {
        if (commitTimerRef.current !== null) {
            window.clearTimeout(commitTimerRef.current);
            commitTimerRef.current = null;
        }
    }, []);

    const mergeTranscriptChunk = (prev: string, incoming: string): string => {
        if (!prev) return incoming;
        if (!incoming) return prev;
        if (incoming.startsWith(prev)) return incoming;
        if (prev.endsWith(incoming)) return prev;
        const needsSpace = /[a-zA-Z0-9.,!?]$/.test(prev) && /^[a-zA-Z0-9]/.test(incoming);
        return needsSpace ? `${prev} ${incoming}` : `${prev}${incoming}`;
    };

    const syncLiveDisplay = useCallback(() => {
        setActiveInput(mergeTranscriptChunk(activeInputRef.current, stagingInputRef.current));
        setActiveOutput(mergeTranscriptChunk(activeOutputRef.current, stagingOutputRef.current));
    }, []);

    /**
     * Confidently identify which language side ('A' or 'B') the *output* text is written in,
     * using both inputText and outputText. Avoids false Chinese classification on short
     * Japanese Kanji-only opening fragments like "民間機関".
     */
    const detectConfidentOutputSide = useCallback((inputText: string, outputText: string, a: Language, b: Language): 'A' | 'B' | null => {
        const out = (outputText || '').trim();
        const inp = (inputText || '').trim();
        if (!out && !inp) return null;

        const codeA = resolveLiveTranslateLanguageCode(a.code);
        const codeB = resolveLiveTranslateLanguageCode(b.code);
        const hasJaZhPair = (codeA === 'ja' && codeB.startsWith('zh')) || (codeB === 'ja' && codeA.startsWith('zh'));

        const countScripts = (txt: string) => ({
            kana: (txt.match(/[\u3040-\u309F\u30A0-\u30FF]/g) || []).length,
            hangul: (txt.match(/[\uAC00-\uD7AF\u1100-\u11FF]/g) || []).length,
            cyrillic: (txt.match(/[\u0400-\u04FF]/g) || []).length,
            hanzi: (txt.match(/[\u4E00-\u9FFF]/g) || []).length,
            latin: (txt.match(/[a-zA-ZÀ-ÿ]/g) || []).length,
        });

        const outS = countScripts(out);
        const inpS = countScripts(inp);

        if (hasJaZhPair) {
            const jaSide: 'A' | 'B' = codeA === 'ja' ? 'A' : 'B';
            const zhSide: 'A' | 'B' = codeA === 'ja' ? 'B' : 'A';
            // Any Kana in output immediately guarantees output is Japanese
            if (outS.kana > 0) return jaSide;
            // Any Kana in input immediately guarantees input is Japanese -> output is Chinese
            if (inpS.kana > 0) return zhSide;
            // Without Kana anywhere, only classify output as Chinese once there's a substantial Hanzi span (>= 12 chars)
            if (outS.hanzi >= 12) return zhSide;
            if (inpS.hanzi >= 12) return jaSide;
            return null;
        }

        const scoreOutput = (code: string, s: ReturnType<typeof countScripts>): number => {
            if (code === 'ja') return s.kana > 0 ? 3 : 0;
            if (code.startsWith('zh')) return s.kana === 0 && s.hanzi >= 3 ? 3 : 0;
            if (code === 'ko') return s.hangul >= 2 ? 3 : 0;
            if (code === 'ru') return s.cyrillic >= 2 ? 3 : 0;
            if (['en', 'es', 'fr', 'de', 'it'].includes(code)) {
                return s.latin >= 4 && s.hanzi === 0 && s.kana === 0 && s.hangul === 0 ? 2 : 0;
            }
            return 0;
        };

        const outA = scoreOutput(codeA, outS);
        const outB = scoreOutput(codeB, outS);
        if (outA >= 2 && outB === 0) return 'A';
        if (outB >= 2 && outA === 0) return 'B';

        // Fallback to input script (inverted to get output side)
        const inpA = scoreOutput(codeA, inpS);
        const inpB = scoreOutput(codeB, inpS);
        if (inpA >= 2 && inpB === 0) return 'B';
        if (inpB >= 2 && inpA === 0) return 'A';

        return null;
    }, []);

    const pushTurnBubble = useCallback((origRaw: string, transRaw: string) => {
        const orig = origRaw.trim();
        const trans = transRaw.trim();
        if (!orig && !trans) return;

        const a = langARef.current;
        const b = langBRef.current;
        const nameA = t(a.name);
        const nameB = t(b.name);
        const outSide = detectConfidentOutputSide(orig, trans, a, b);

        let directionLabel = `${nameA} ↔ ${nameB}`;
        if (outSide === 'B') {
            directionLabel = `${nameA} → ${nameB}`;
        } else if (outSide === 'A') {
            directionLabel = `${nameB} → ${nameA}`;
        }

        const newTurn: ConversationTurn = {
            id: Date.now() + Math.floor(Math.random() * 1000),
            originalText: orig,
            translatedText: trans,
            directionLabel,
            speakerSide: outSide || undefined,
            timestamp: Date.now(),
        };

        setTurns(prev => [...prev, newTurn]);
    }, [detectConfidentOutputSide, t]);

    const promoteStagingOrMerge = useCallback((): boolean => {
        const stgIn = stagingInputRef.current;
        const stgOut = stagingOutputRef.current;
        if (!stgIn && !stgOut) return false;

        const actIn = activeInputRef.current;
        const actOut = activeOutputRef.current;
        if (!actIn && !actOut) {
            activeInputRef.current = stgIn;
            activeOutputRef.current = stgOut;
            stagingInputRef.current = '';
            stagingOutputRef.current = '';
            isSubTurnStagingRef.current = false;
            return false;
        }

        const activeSide = detectConfidentOutputSide(actIn, actOut, langARef.current, langBRef.current);
        const stagingSide = detectConfidentOutputSide(stgIn, stgOut, langARef.current, langBRef.current);

        if (activeSide && stagingSide && activeSide !== stagingSide) {
            // Language genuinely switched -> commit active first, then promote staging
            pushTurnBubble(actIn, actOut);
            activeInputRef.current = stgIn;
            activeOutputRef.current = stgOut;
            stagingInputRef.current = '';
            stagingOutputRef.current = '';
            isSubTurnStagingRef.current = false;
            return true;
        }

        if (activeSide && stagingSide && activeSide === stagingSide) {
            // Same speaker continuing -> merge staging into active
            activeInputRef.current = mergeTranscriptChunk(actIn, stgIn);
            activeOutputRef.current = mergeTranscriptChunk(actOut, stgOut);
            stagingInputRef.current = '';
            stagingOutputRef.current = '';
            isSubTurnStagingRef.current = false;
            return false;
        }

        return false;
    }, [detectConfidentOutputSide, pushTurnBubble]);

    const commitActiveTurn = useCallback(() => {
        clearCommitTimer();
        // Resolve any staged sub-turn before finalizing
        if (stagingInputRef.current || stagingOutputRef.current) {
            const switched = promoteStagingOrMerge();
            if (!switched && (stagingInputRef.current || stagingOutputRef.current)) {
                // Uncertain language on short final trailing piece: merge into active so nothing is lost
                activeInputRef.current = mergeTranscriptChunk(activeInputRef.current, stagingInputRef.current);
                activeOutputRef.current = mergeTranscriptChunk(activeOutputRef.current, stagingOutputRef.current);
                stagingInputRef.current = '';
                stagingOutputRef.current = '';
            }
        }

        pushTurnBubble(activeInputRef.current, activeOutputRef.current);
        activeInputRef.current = '';
        activeOutputRef.current = '';
        stagingInputRef.current = '';
        stagingOutputRef.current = '';
        isSubTurnStagingRef.current = false;
        hasOutputTranscriptionRef.current = false;
        setActiveInput('');
        setActiveOutput('');
    }, [clearCommitTimer, promoteStagingOrMerge, pushTurnBubble]);

    const scheduleCommitTurn = useCallback((delayMs: number = 2800) => {
        clearCommitTimer();
        commitTimerRef.current = window.setTimeout(() => {
            // Never split while translated voice is still actively playing back
            if (isModelSpeakingRef.current) {
                scheduleCommitTurn(1000);
                return;
            }
            commitActiveTurn();
        }, delayMs);
    }, [clearCommitTimer, commitActiveTurn]);

    const buildBilingualInstruction = useCallback((a: Language, b: Language) => {
        const nameA = t(a.name);
        const nameB = t(b.name);
        const codeA = resolveLiveTranslateLanguageCode(a.code);
        const codeB = resolveLiveTranslateLanguageCode(b.code);
        return `You are a real-time bilingual conversation interpreter between ${nameA} (${codeA}) and ${nameB} (${codeB}). Automatically detect which of the two languages is being spoken: if the speaker speaks ${nameA}, translate naturally and accurately into ${nameB}; if the speaker speaks ${nameB}, translate naturally and accurately into ${nameA}. Output ONLY the translated speech without explanations, greetings, or extra commentary.`;
    }, [t]);

    const startSession = useCallback(async (modelToUse: GeminiLiveModel) => {
        if (!apiKey) {
            onShowNotification(t('conversation.apiKeyRequired'), 'error');
            return;
        }
        if (!liveServiceRef.current) return;

        activeInputRef.current = '';
        activeOutputRef.current = '';
        stagingInputRef.current = '';
        stagingOutputRef.current = '';
        isSubTurnStagingRef.current = false;
        hasOutputTranscriptionRef.current = false;
        clearCommitTimer();
        setActiveInput('');
        setActiveOutput('');
        setIsListening(true);

        const instruction = buildBilingualInstruction(langARef.current, langBRef.current);
        try {
            await liveServiceRef.current.start(apiKey, langBRef.current.code, {
                model: modelToUse,
                systemInstruction: instruction,
                echoTargetLanguage: false,
                enableAudioPlayback: !isTextOnlyRef.current,
                useTranslationConfig: modelToUse === 'gemini-4-live-translate',
                vadSilenceDurationMs: modelToUse === 'gemini-4-live' ? 1200 : undefined,
            });
        } catch (err: any) {
            onShowNotification(err?.message || 'Failed to start conversation session', 'error');
            setIsListening(false);
        }
    }, [apiKey, buildBilingualInstruction, onShowNotification, t]);

    const restartTimerRef = useRef<number | null>(null);
    const clearRestartTimer = useCallback(() => {
        if (restartTimerRef.current !== null) {
            clearTimeout(restartTimerRef.current);
            restartTimerRef.current = null;
        }
    }, []);

    // Keep latest callbacks in refs so the GeminiLiveService effect only depends on `isOpen`
    const handlersRef = useRef({
        commitActiveTurn,
        onShowNotification,
        promoteStagingOrMerge,
        scheduleCommitTurn,
        startSession,
        syncLiveDisplay,
        t,
    });
    useEffect(() => {
        handlersRef.current = {
            commitActiveTurn,
            onShowNotification,
            promoteStagingOrMerge,
            scheduleCommitTurn,
            startSession,
            syncLiveDisplay,
            t,
        };
    });

    useEffect(() => {
        if (!isOpen) return;

        let isUnmounting = false;
        const service = new GeminiLiveService({
            onOpen: () => {
                hasAttemptedFallbackRef.current = false;
            },
            onClose: () => {
                if (isUnmounting) return;
                handlersRef.current.commitActiveTurn();
                setIsListening(false);
                setLiveStatus('disconnected');
            },
            onError: (err) => {
                if (isUnmounting) return;
                // Automatic fallback to gemini-4-live if gemini-4-live-translate fails
                if (engineModelRef.current === 'gemini-4-live-translate' && !hasAttemptedFallbackRef.current) {
                    hasAttemptedFallbackRef.current = true;
                    setEngineModel('gemini-4-live');
                    handlersRef.current.onShowNotification(handlersRef.current.t('conversation.fallbackActivated'), 'info');
                    service.stop();
                    clearRestartTimer();
                    restartTimerRef.current = window.setTimeout(() => {
                        restartTimerRef.current = null;
                        if (!isUnmounting) {
                            handlersRef.current.startSession('gemini-4-live');
                        }
                    }, 150);
                    return;
                }
                handlersRef.current.onShowNotification(err, 'error');
                setIsListening(false);
                setLiveStatus('disconnected');
            },
            onInputTranscription: (text) => {
                if (isUnmounting) return;
                if (isSubTurnStagingRef.current) {
                    stagingInputRef.current = mergeTranscriptChunk(stagingInputRef.current, text);
                    handlersRef.current.promoteStagingOrMerge();
                } else {
                    activeInputRef.current = mergeTranscriptChunk(activeInputRef.current, text);
                }
                handlersRef.current.syncLiveDisplay();
                handlersRef.current.scheduleCommitTurn(4500);
            },
            onOutputTranscription: (text) => {
                if (isUnmounting) return;
                hasOutputTranscriptionRef.current = true;
                if (isSubTurnStagingRef.current) {
                    stagingOutputRef.current = mergeTranscriptChunk(stagingOutputRef.current, text);
                    handlersRef.current.promoteStagingOrMerge();
                } else {
                    activeOutputRef.current = mergeTranscriptChunk(activeOutputRef.current, text);
                }
                handlersRef.current.syncLiveDisplay();
                handlersRef.current.scheduleCommitTurn(4500);
            },
            onText: (text) => {
                if (isUnmounting || hasOutputTranscriptionRef.current || !text) return;
                if (isSubTurnStagingRef.current) {
                    stagingOutputRef.current = mergeTranscriptChunk(stagingOutputRef.current, text);
                    handlersRef.current.promoteStagingOrMerge();
                } else {
                    activeOutputRef.current = mergeTranscriptChunk(activeOutputRef.current, text);
                }
                handlersRef.current.syncLiveDisplay();
                handlersRef.current.scheduleCommitTurn(4500);
            },
            onTurnComplete: () => {
                if (isUnmounting) return;
                // Finalize any pending staging comparison when a sub-turn finishes
                if (isSubTurnStagingRef.current && (stagingInputRef.current || stagingOutputRef.current)) {
                    const switched = handlersRef.current.promoteStagingOrMerge();
                    if (!switched && (stagingInputRef.current || stagingOutputRef.current)) {
                        activeInputRef.current = mergeTranscriptChunk(activeInputRef.current, stagingInputRef.current);
                        activeOutputRef.current = mergeTranscriptChunk(activeOutputRef.current, stagingOutputRef.current);
                        stagingInputRef.current = '';
                        stagingOutputRef.current = '';
                    }
                    handlersRef.current.syncLiveDisplay();
                }
                // Only stage the *next* sub-turn if we actually have content in active
                if (activeInputRef.current || activeOutputRef.current) {
                    isSubTurnStagingRef.current = true;
                    handlersRef.current.scheduleCommitTurn(2800);
                }
            },
            onStatusChange: (status) => {
                if (!isUnmounting) setLiveStatus(status);
            },
            onSpeakingChange: (speaking) => {
                isModelSpeakingRef.current = speaking;
                if (!isUnmounting) setIsModelSpeaking(speaking);
            }
        });

        liveServiceRef.current = service;

        return () => {
            isUnmounting = true;
            clearRestartTimer();
            clearCommitTimer();
            service.stop();
            liveServiceRef.current = null;
        };
    }, [isOpen, clearCommitTimer, clearRestartTimer]);

    useEffect(() => {
        if (scrollEndRef.current) {
            scrollEndRef.current.scrollIntoView({ behavior: 'smooth' });
        }
    }, [turns, activeInput, activeOutput]);

    if (!isOpen) return null;

    const handleToggleMic = () => {
        if (isListening) {
            liveServiceRef.current?.stop();
            commitActiveTurn();
            setIsListening(false);
        } else {
            hasAttemptedFallbackRef.current = false;
            startSession(engineModel);
        }
    };

    const handleToggleTextOnly = () => {
        const next = !isTextOnly;
        setIsTextOnly(next);
        liveServiceRef.current?.setAudioPlaybackEnabled(!next);
    };

    const handleSwapLanguages = () => {
        if (isListening) {
            liveServiceRef.current?.stop();
            setIsListening(false);
        }
        const prevA = langA;
        setLangA(langB);
        setLangB(prevA);
    };

    const handleToggleEngine = () => {
        const nextModel: GeminiLiveModel = engineModel === 'gemini-4-live-translate'
            ? 'gemini-4-live'
            : 'gemini-4-live-translate';
        setEngineModel(nextModel);
        if (isListening) {
            liveServiceRef.current?.stop();
            clearRestartTimer();
            restartTimerRef.current = window.setTimeout(() => {
                restartTimerRef.current = null;
                startSession(nextModel);
            }, 150);
        }
    };

    const handleClearTurns = () => {
        setTurns([]);
        setExpandedOriginalIds({});
        activeInputRef.current = '';
        activeOutputRef.current = '';
        stagingInputRef.current = '';
        stagingOutputRef.current = '';
        isSubTurnStagingRef.current = false;
        hasOutputTranscriptionRef.current = false;
        clearCommitTimer();
        setActiveInput('');
        setActiveOutput('');
    };

    const handleClose = () => {
        clearRestartTimer();
        liveServiceRef.current?.stop();
        setIsListening(false);
        onClose();
    };

    const toggleOriginal = (id: number) => {
        setExpandedOriginalIds(prev => ({ ...prev, [id]: !prev[id] }));
    };

    const latestTurn = turns.length > 0 ? turns[turns.length - 1] : null;
    const faceTopText = activeOutput || latestTurn?.translatedText || '';
    const faceBottomText = activeInput || latestTurn?.originalText || '';

    return (
        <div className="fixed inset-0 z-50 bg-slate-100 flex flex-col">
            {/* Top Header (2-row responsive on mobile, 1-row on sm+) */}
            <header className="bg-white border-b border-gray-200 px-3 py-2 flex flex-wrap sm:flex-nowrap items-center justify-between gap-2 shrink-0 shadow-sm">
                <div className="flex items-center gap-1.5">
                    <button
                        onClick={handleClose}
                        className="p-2 rounded-lg text-gray-600 hover:bg-gray-100 transition-colors"
                        aria-label="Close"
                    >
                        <X className="w-5 h-5" />
                    </button>
                    <h2 className="font-semibold text-gray-800 text-sm sm:text-base">
                        {t('conversation.title')}
                    </h2>
                </div>

                {/* Language Pair Bar (moves to Row 2 on small mobile screens so action buttons never overflow) */}
                <div className="order-last sm:order-none w-full sm:w-auto flex items-center justify-center gap-1.5 bg-slate-100 px-2.5 py-1.5 rounded-xl">
                    <LanguageSelector
                        selectedLang={langA}
                        setSelectedLang={(l) => {
                            if (isListening) { liveServiceRef.current?.stop(); setIsListening(false); }
                            setLangA(l);
                        }}
                        languages={SELECTABLE_LANGUAGES}
                        compact
                    />
                    <button
                        onClick={handleSwapLanguages}
                        className="p-1.5 rounded-full hover:bg-white text-gray-600 transition-colors shrink-0"
                        title="Swap"
                    >
                        <ArrowLeftRight className="w-4 h-4" />
                    </button>
                    <LanguageSelector
                        selectedLang={langB}
                        setSelectedLang={(l) => {
                            if (isListening) { liveServiceRef.current?.stop(); setIsListening(false); }
                            setLangB(l);
                        }}
                        languages={SELECTABLE_LANGUAGES}
                        compact
                        alignRight
                    />
                </div>

                {/* Right Controls: Engine Fallback Toggle + Face-to-Face + Clear */}
                <div className="flex items-center gap-1.5 shrink-0">
                    <button
                        onClick={handleToggleEngine}
                        className={`px-2 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1 border transition-colors ${
                            engineModel === 'gemini-4-live'
                                ? 'bg-amber-50 border-amber-300 text-amber-800'
                                : 'bg-indigo-50 border-indigo-200 text-indigo-700'
                        }`}
                        title={engineModel === 'gemini-4-live-translate'
                            ? t('conversation.switchToFallback')
                            : t('conversation.switchToPrimary')}
                    >
                        {engineModel === 'gemini-4-live' ? <RefreshCw className="w-3.5 h-3.5" /> : <Sparkles className="w-3.5 h-3.5" />}
                        <span className="hidden md:inline">
                            {engineModel === 'gemini-4-live' ? t('conversation.engineFallback') : t('conversation.enginePrimary')}
                        </span>
                    </button>

                    <button
                        onClick={() => setIsFaceToFace(prev => !prev)}
                        className={`p-2 rounded-lg transition-colors flex items-center gap-1 text-sm ${
                            isFaceToFace
                                ? 'bg-blue-600 text-white'
                                : 'text-gray-600 hover:bg-gray-100'
                        }`}
                        title={isFaceToFace ? t('conversation.standardView') : t('conversation.faceToFace')}
                    >
                        <FlipVertical2 className="w-4 h-4" />
                    </button>

                    <button
                        onClick={handleClearTurns}
                        disabled={turns.length === 0 && !activeInput && !activeOutput}
                        className="p-2 rounded-lg text-gray-500 hover:bg-gray-100 disabled:opacity-30 transition-colors"
                        title={t('conversation.clearHistory')}
                    >
                        <Trash2 className="w-4 h-4" />
                    </button>
                </div>
            </header>

            {/* Body: Standard Conversation View OR Face-to-Face Split View */}
            {isFaceToFace ? (
                <div className="flex-1 flex flex-col min-h-0 p-3 gap-3">
                    {/* Top Half (Rotated 180° for the other person) */}
                    <div className="flex-1 bg-white rounded-2xl shadow-sm border border-gray-200 p-5 flex flex-col justify-between rotate-180 min-h-0 overflow-y-auto">
                        <div className="text-xs font-medium text-gray-400 uppercase tracking-wide text-center">
                            {t(langA.name)}
                        </div>
                        <div className="flex-1 flex items-center justify-center text-center py-2">
                            {faceTopText ? (
                                <p className="text-2xl sm:text-3xl font-medium text-gray-800 leading-relaxed break-words">
                                    {faceTopText}
                                </p>
                            ) : (
                                <p className="text-lg text-gray-400">
                                    {t('conversation.tapMicShortHint')}
                                </p>
                            )}
                        </div>
                        <div className="h-4" />
                    </div>

                    {/* Middle Unified Control Strip */}
                    <div className="flex items-center justify-center gap-4 py-1 shrink-0">
                        <button
                            onClick={() => setIsFaceToFace(false)}
                            className="p-3 rounded-full bg-white border border-gray-200 text-gray-600 hover:bg-gray-50 shadow-sm"
                            title={t('conversation.standardView')}
                        >
                            <X className="w-5 h-5" />
                        </button>

                        <button
                            onClick={handleToggleMic}
                            className={`px-8 py-3.5 rounded-full font-medium text-white shadow-md flex items-center gap-2 transition-all ${
                                isListening
                                    ? 'bg-red-500 hover:bg-red-600 animate-pulse'
                                    : 'bg-blue-600 hover:bg-blue-700'
                            }`}
                        >
                            {isListening ? (
                                <>
                                    <Square className="w-5 h-5 fill-current" />
                                    <span>{liveStatus === 'connecting' ? t('conversation.connecting') : t('conversation.stopMic')}</span>
                                </>
                            ) : (
                                <>
                                    <Mic className="w-5 h-5" />
                                    <span>{t('conversation.startMic')}</span>
                                </>
                            )}
                        </button>

                        <button
                            onClick={handleToggleTextOnly}
                            className={`p-3 rounded-full border shadow-sm transition-colors ${
                                isTextOnly
                                    ? 'bg-gray-800 border-gray-800 text-white'
                                    : 'bg-white border-gray-200 text-gray-700 hover:bg-gray-50'
                            }`}
                            title={isTextOnly ? t('conversation.textOnly') : t('conversation.voiceOn')}
                        >
                            {isTextOnly ? <VolumeX className="w-5 h-5" /> : <Volume2 className="w-5 h-5" />}
                        </button>
                    </div>

                    {/* Bottom Half (Normal orientation for self) */}
                    <div className="flex-1 bg-white rounded-2xl shadow-sm border border-gray-200 p-5 flex flex-col justify-between min-h-0 overflow-y-auto">
                        <div className="text-xs font-medium text-gray-400 uppercase tracking-wide text-center">
                            {t(langB.name)}
                        </div>
                        <div className="flex-1 flex items-center justify-center text-center py-2">
                            {faceBottomText ? (
                                <p className="text-2xl sm:text-3xl font-medium text-gray-800 leading-relaxed break-words">
                                    {faceBottomText}
                                </p>
                            ) : (
                                <p className="text-lg text-gray-400">
                                    {t('conversation.tapMicShortHint')}
                                </p>
                            )}
                        </div>
                        <div className="h-4" />
                    </div>
                </div>
            ) : (
                <>
                    {/* Standard Stacked Conversation Feed */}
                    <div className="flex-1 overflow-y-auto p-4 space-y-3 max-w-3xl w-full mx-auto">
                        {turns.length === 0 && !activeInput && !activeOutput && (
                            <div className="h-full flex flex-col items-center justify-center text-center text-gray-400 py-16">
                                <div className="w-16 h-16 rounded-full bg-blue-50 text-blue-500 flex items-center justify-center mb-4">
                                    <Mic className="w-8 h-8" />
                                </div>
                                <p className="text-base font-medium text-gray-600">
                                    {t('conversation.tapMicHint')}
                                </p>
                                <p className="text-xs text-gray-400 mt-1">
                                    {t(langA.name)} ↔ {t(langB.name)} · {t('conversation.autoBidirectional')}
                                </p>
                            </div>
                        )}

                        {turns.map((turn) => {
                            const isOriginalExpanded = !!expandedOriginalIds[turn.id];
                            return (
                                <div
                                    key={turn.id}
                                    className={`rounded-2xl shadow-sm border p-4 space-y-2 ${
                                        turn.speakerSide === 'A'
                                            ? 'bg-indigo-50/50 border-indigo-200'
                                            : 'bg-white border-gray-200'
                                    }`}
                                >
                                    <div className="flex items-center justify-between text-xs text-gray-500">
                                        <span className="font-medium">{turn.directionLabel}</span>
                                        <div className="flex items-center gap-1">
                                            {onSpeakText && turn.translatedText && (
                                                <button
                                                    onClick={() => onSpeakText(turn.translatedText, turn.speakerSide === 'A' ? langB.code : langA.code)}
                                                    className="p-1.5 rounded-full hover:bg-gray-100 text-gray-600"
                                                    title={t('conversation.replayAudio')}
                                                >
                                                    <Volume2 className="w-4 h-4" />
                                                </button>
                                            )}
                                            <button
                                                onClick={() => navigator.clipboard.writeText(turn.translatedText).catch(() => {})}
                                                className="p-1.5 rounded-full hover:bg-gray-100 text-gray-600"
                                                title={t('conversation.copyText')}
                                            >
                                                <Copy className="w-4 h-4" />
                                            </button>
                                            {turn.originalText && (
                                                <button
                                                    onClick={() => toggleOriginal(turn.id)}
                                                    className="p-1.5 rounded-full hover:bg-gray-100 text-gray-600"
                                                    title={isOriginalExpanded ? t('conversation.hideOriginal') : t('conversation.showOriginal')}
                                                >
                                                    {isOriginalExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                                                </button>
                                            )}
                                        </div>
                                    </div>

                                    {isOriginalExpanded && turn.originalText && (
                                        <p className="text-sm text-gray-500 border-b border-gray-100 pb-2">
                                            {turn.originalText}
                                        </p>
                                    )}

                                    <p className="text-xl text-gray-900 leading-relaxed break-words">
                                        {turn.translatedText || turn.originalText}
                                    </p>
                                </div>
                            );
                        })}

                        {/* Live Streaming Turn Preview */}
                        {(activeInput || activeOutput) && (
                            <div className="bg-blue-50/70 rounded-2xl border border-blue-200 p-4 space-y-2">
                                <div className="flex items-center justify-between text-xs text-blue-600 font-medium">
                                    <span>{t('conversation.listening')}</span>
                                    {isModelSpeaking && <Volume2 className="w-4 h-4 animate-pulse" />}
                                </div>
                                {activeInput && (
                                    <p className="text-sm text-gray-600 border-b border-blue-100 pb-2">
                                        {activeInput}
                                    </p>
                                )}
                                <p className="text-xl text-gray-900 leading-relaxed break-words">
                                    {activeOutput || '...'}
                                </p>
                            </div>
                        )}
                        <div ref={scrollEndRef} />
                    </div>

                    {/* Bottom Unified Action Bar */}
                    <footer className="bg-white border-t border-gray-200 px-4 py-3 shrink-0">
                        <div className="max-w-3xl mx-auto flex flex-col items-center gap-2">
                            <p className="text-xs text-gray-500">
                                {isListening
                                    ? (liveStatus === 'connecting' ? t('conversation.connecting') : t('conversation.listening'))
                                    : t('conversation.tapMicHint')}
                            </p>
                            <div className="flex items-center justify-center gap-3 w-full">
                                <button
                                    onClick={handleToggleTextOnly}
                                    className={`px-4 py-2.5 rounded-full text-sm font-medium border flex items-center gap-2 transition-colors ${
                                        isTextOnly
                                            ? 'bg-gray-800 border-gray-800 text-white'
                                            : 'bg-slate-100 border-gray-200 text-gray-700 hover:bg-gray-200'
                                    }`}
                                >
                                    {isTextOnly ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
                                    <span>{t('conversation.textOnly')}</span>
                                </button>

                                <button
                                    onClick={handleToggleMic}
                                    className={`px-7 py-3 rounded-full text-white font-medium shadow-md flex items-center gap-2 transition-all ${
                                        isListening
                                            ? 'bg-red-500 hover:bg-red-600 animate-pulse'
                                            : 'bg-blue-600 hover:bg-blue-700'
                                    }`}
                                    aria-label={isListening ? t('conversation.stopMic') : t('conversation.startMic')}
                                >
                                    {isListening ? <Square className="w-5 h-5 fill-current" /> : <Mic className="w-5 h-5" />}
                                    <span>{isListening ? t('conversation.stopMic') : t('conversation.startMic')}</span>
                                </button>
                            </div>
                        </div>
                    </footer>
                </>
            )}
        </div>
    );
};

export default ConversationModal;
