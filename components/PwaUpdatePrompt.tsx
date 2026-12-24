import React, { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { useRegisterSW } from 'virtual:pwa-register/react';
import { RefreshCw, X } from 'lucide-react';

const UPDATE_CHECK_INTERVAL_MS = 30 * 60 * 1000;
const UPDATE_CHECK_THROTTLE_MS = 30 * 1000;

const PwaUpdatePrompt: React.FC = () => {
    const { t } = useTranslation();
    const registrationRef = useRef<ServiceWorkerRegistration | null>(null);
    const lastCheckRef = useRef<number>(0);

    const checkForUpdate = () => {
        if (!navigator.onLine || !registrationRef.current) return;
        const now = Date.now();
        if (now - lastCheckRef.current < UPDATE_CHECK_THROTTLE_MS) return;
        lastCheckRef.current = now;
        registrationRef.current.update().catch(() => {});
    };

    const {
        needRefresh: [needRefresh, setNeedRefresh],
        updateServiceWorker,
    } = useRegisterSW({
        onRegisteredSW(_swUrl, registration) {
            registrationRef.current = registration || null;
            if (registration) {
                lastCheckRef.current = Date.now();
                registration.update().catch(() => {});
            }
        },
        onRegisterError(error) {
            console.error('SW registration error:', error);
        },
    });

    useEffect(() => {
        const handleVisibilityChange = () => {
            if (document.visibilityState === 'visible') {
                checkForUpdate();
            }
        };
        const handleFocus = () => checkForUpdate();
        const handleOnline = () => checkForUpdate();

        document.addEventListener('visibilitychange', handleVisibilityChange);
        window.addEventListener('focus', handleFocus);
        window.addEventListener('online', handleOnline);

        const intervalId = window.setInterval(() => {
            checkForUpdate();
        }, UPDATE_CHECK_INTERVAL_MS);

        return () => {
            document.removeEventListener('visibilitychange', handleVisibilityChange);
            window.removeEventListener('focus', handleFocus);
            window.removeEventListener('online', handleOnline);
            window.clearInterval(intervalId);
        };
    }, []);

    if (!needRefresh) return null;

    return (
        <div
            role="status"
            aria-live="polite"
            className="fixed bottom-[calc(1rem+env(safe-area-inset-bottom))] left-1/2 -translate-x-1/2 z-50 w-[calc(100%-2rem)] max-w-md bg-slate-900 text-white px-4 py-3 rounded-xl shadow-2xl border border-slate-700 flex items-center justify-between gap-3"
        >
            <div className="flex items-center gap-2.5 min-w-0">
                <RefreshCw className="w-4 h-4 text-blue-400 shrink-0" />
                <span className="text-sm font-medium">{t('notifications.pwaUpdateAvailable')}</span>
            </div>
            <div className="flex items-center gap-2 shrink-0">
                <button
                    type="button"
                    onClick={() => updateServiceWorker(true)}
                    className="bg-blue-500 hover:bg-blue-600 text-white text-xs font-semibold px-3 py-1.5 rounded-lg whitespace-nowrap transition-colors"
                >
                    {t('notifications.pwaUpdateButton')}
                </button>
                <button
                    type="button"
                    onClick={() => setNeedRefresh(false)}
                    aria-label={t('notifications.pwaDismissButton')}
                    className="text-slate-400 hover:text-white p-1 rounded-md transition-colors"
                >
                    <X className="w-4 h-4" />
                </button>
            </div>
        </div>
    );
};

export default PwaUpdatePrompt;
