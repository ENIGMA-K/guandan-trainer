// AI 教练共用：useAiCoach hook（状态 + 流式调用）+ Key 面板 + 结果面板
// 复盘页（Replay）与总览页（Overview）共用

import { useRef, useState, type RefObject } from 'react';
import {
  callDeepSeek, loadAiSettings, saveAiSettings, type AiSettings, type ChatMessage,
} from './aiCoach';

export interface AiRunResult {
  readonly label: string;
  readonly text: string;
}

export interface AiCoachApi {
  readonly settings: AiSettings;
  readonly setSettings: (s: AiSettings) => void;
  readonly saveKey: () => void;
  readonly busy: boolean;
  readonly error: string | null;
  readonly output: AiRunResult | null;
  readonly outRef: RefObject<HTMLElement | null>;
  readonly run: (label: string, messages: ChatMessage[]) => void;
  readonly stop: () => void;
  readonly clear: () => void;
}

export function useAiCoach(): AiCoachApi {
  const [settings, setSettings] = useState<AiSettings>(() => loadAiSettings());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [output, setOutput] = useState<AiRunResult | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const outRef = useRef<HTMLElement | null>(null);

  function stop(): void {
    abortRef.current?.abort();
    abortRef.current = null;
    setBusy(false);
  }

  function clear(): void {
    setOutput(null);
    setError(null);
  }

  function saveKey(): void {
    saveAiSettings(settings);
  }

  function run(label: string, messages: ChatMessage[]): void {
    if (!settings.apiKey.trim()) {
      setError('先在「AI 教练」面板填入 DeepSeek API Key');
      setOutput({ label, text: '' });
      return;
    }
    abortRef.current?.abort();
    const ac = new AbortController();
    abortRef.current = ac;
    setBusy(true);
    setError(null);
    setOutput({ label, text: '' });
    window.setTimeout(() => outRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }), 60);
    void (async () => {
      try {
        const text = await callDeepSeek({
          apiKey: settings.apiKey.trim(),
          messages,
          signal: ac.signal,
          onDelta: (full) => setOutput({ label, text: full }),
        });
        setOutput({ label, text });
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        const msg = err instanceof Error ? err.message : String(err);
        setError(msg === 'Failed to fetch'
          ? '网络错误：无法连接 api.deepseek.com（或浏览器拦截了请求）'
          : msg);
      } finally {
        if (abortRef.current === ac) {
          abortRef.current = null;
          setBusy(false);
        }
      }
    })();
  }

  return { settings, setSettings, saveKey, busy, error, output, outRef, run, stop, clear };
}

interface AiKeyPanelProps {
  readonly settings: AiSettings;
  readonly onChange: (s: AiSettings) => void;
  readonly onSave: () => void;
  readonly note?: string;
}

export function AiKeyPanel({ settings, onChange, onSave, note }: AiKeyPanelProps) {
  return (
    <div className="ai-config">
      <input
        type="password"
        className="ai-input"
        aria-label="DeepSeek API Key"
        placeholder="填入 DeepSeek API Key（sk-…）"
        value={settings.apiKey}
        onChange={(e) => onChange({ apiKey: e.target.value })}
        onBlur={onSave}
      />
      <button type="button" className="btn btn-ghost" onClick={onSave}>保存 Key</button>
      <span className="ai-note">
        {note ?? '只存在本机 localStorage · 浏览器直连 api.deepseek.com · 模型 deepseek-flash'}
      </span>
    </div>
  );
}

interface AiResultPanelProps {
  readonly busy: boolean;
  readonly error: string | null;
  readonly output: AiRunResult | null;
  readonly onStop: () => void;
  readonly onClear: () => void;
  readonly outRef?: RefObject<HTMLElement | null>;
  readonly busyText?: string;
}

export function AiResultPanel({
  busy, error, output, onStop, onClear, outRef, busyText,
}: AiResultPanelProps) {
  if (!output && !error) return null;
  return (
    <section className="panel ai-result-panel" ref={outRef}>
      <div className="panel-head">
        <span className="eyebrow">
          AI 分析{output?.label ? ` · ${output.label}` : ''}{busy ? ' · 分析中…' : ''}
        </span>
        <div className="toolbar">
          {busy
            ? <button type="button" className="btn btn-ghost" onClick={onStop}>停止</button>
            : <button type="button" className="btn btn-ghost" onClick={onClear}>关闭</button>}
        </div>
      </div>
      {error && <p className="warn-line">{error}</p>}
      {output && output.text !== '' && <div className="ai-result">{output.text}</div>}
      {busy && !output?.text && <p className="empty-note">{busyText ?? 'DeepSeek（deepseek-flash）正在分析…'}</p>}
    </section>
  );
}
