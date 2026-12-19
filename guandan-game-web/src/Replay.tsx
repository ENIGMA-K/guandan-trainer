// 复盘视图：时间轴回放 + 逐手 AI 建议

import { useMemo, useRef, useState } from 'react';
import type { Card, RuleContext } from '../../guandan-core/src/types';
import type { DealAction, Seat } from '../../guandan-core/src/game/types';
import { replaySteps, reviewDecisions, type DecisionReview } from '../../guandan-core/src/game/replay';
import { identifyPlay } from '../../guandan-core/src/game/plays';
import type { AiAction } from '../../guandan-core/src/game/ai';
import { CardsStack } from './CardView';
import {
  COMBO_LABEL, RANK_NAME, TEAM_LABEL, cardsText, levelLabel, seatLabel,
} from './labels';
import type { StoredGame } from './storage';
import {
  buildDealMessages, buildDecisionMessages, callDeepSeek,
  loadAiSettings, saveAiSettings, type AiSettings, type ChatMessage,
} from './aiCoach';

interface ReplayProps {
  readonly games: readonly StoredGame[];
  readonly onBack: () => void;
}

function fmtTime(ms: number): string {
  return new Date(ms).toLocaleString('zh-CN', {
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
  });
}

function playLabel(cards: readonly Card[], level: number): string {
  const ctx: RuleContext = { level, variantId: 'official' };
  const desc = identifyPlay(cards, ctx);
  const typeLabel = desc ? COMBO_LABEL[desc.type] : '牌';
  return `${typeLabel} ${cardsText(cards, level)}`;
}

function mineText(a: DealAction, level: number): string {
  return a.kind === 'pass' ? '过牌' : `出 ${playLabel(a.cards, level)}`;
}

function suggestionText(s: AiAction, level: number): string {
  return s.kind === 'pass' ? '过牌' : `出 ${playLabel(s.cards, level)}`;
}

export default function Replay({ games, onBack }: ReplayProps) {
  const ordered = useMemo(() => games.slice().reverse(), [games]);
  const [gameIdx, setGameIdx] = useState(0);
  const [dealIdx, setDealIdx] = useState(0);
  const [stepIdx, setStepIdx] = useState(0);

  // AI 教练（DeepSeek）：Key 只存本机 localStorage
  const [aiSettings, setAiSettings] = useState<AiSettings>(() => loadAiSettings());
  const [aiBusy, setAiBusy] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const [aiOutput, setAiOutput] = useState<{ label: string; text: string } | null>(null);
  const aiAbortRef = useRef<AbortController | null>(null);
  const aiOutRef = useRef<HTMLElement | null>(null);

  const game = ordered[Math.min(gameIdx, ordered.length - 1)];
  const records = game?.records ?? [];
  const record = records[Math.min(dealIdx, records.length - 1)];

  const steps = useMemo(() => (record ? replaySteps(record) : []), [record]);
  const reviews = useMemo(() => (record ? reviewDecisions(record) : []), [record]);
  const maxStep = Math.max(0, steps.length - 1);
  const curStep = Math.min(stepIdx, maxStep);
  const matchedCount = reviews.filter((r) => r.matched).length;

  function stopAi(): void {
    aiAbortRef.current?.abort();
    aiAbortRef.current = null;
    setAiBusy(false);
  }

  async function runAi(label: string, messages: ChatMessage[]): Promise<void> {
    if (!aiSettings.apiKey.trim()) {
      setAiError('先在「AI 教练」面板填入 DeepSeek API Key');
      setAiOutput({ label, text: '' });
      return;
    }
    aiAbortRef.current?.abort();
    const ac = new AbortController();
    aiAbortRef.current = ac;
    setAiBusy(true);
    setAiError(null);
    setAiOutput({ label, text: '' });
    window.setTimeout(() => aiOutRef.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }), 60);
    try {
      const text = await callDeepSeek({
        apiKey: aiSettings.apiKey.trim(),
        messages,
        signal: ac.signal,
        onDelta: (full) => setAiOutput({ label, text: full }),
      });
      setAiOutput({ label, text });
    } catch (err) {
      if ((err as Error).name === 'AbortError') return;
      const msg = err instanceof Error ? err.message : String(err);
      setAiError(msg === 'Failed to fetch'
        ? '网络错误：无法连接 api.deepseek.com（或浏览器拦截了请求）'
        : msg);
    } finally {
      if (aiAbortRef.current === ac) {
        aiAbortRef.current = null;
        setAiBusy(false);
      }
    }
  }

  function analyzeDecision(rv: DecisionReview): void {
    if (!record) return;
    void runAi(
      `第 ${rv.actionIndex + 1} 步 · 第 ${rv.trickNo} 圈`,
      buildDecisionMessages(record, steps, rv),
    );
  }

  function analyzeDeal(): void {
    if (!record) return;
    void runAi(`整副 · 第 ${record.dealNo} 副`, buildDealMessages(record));
  }

  if (ordered.length === 0) {
    return (
      <main className="overview-shell">
        <div className="overview-head">
          <div>
            <div className="eyebrow">REPLAY · TIMELINE REVIEW</div>
            <h2>复盘</h2>
          </div>
          <div className="overview-actions">
            <button type="button" className="btn btn-ghost" onClick={onBack}>← 返回牌桌</button>
          </div>
        </div>
        <section className="panel">
          <p className="empty-note">
            还没有可复盘的记录。先在牌桌打完一副牌，这里会出现时间轴回放与逐手建议。
          </p>
          <button type="button" className="btn btn-primary" onClick={onBack}>去牌桌</button>
        </section>
      </main>
    );
  }

  if (!record) {
    return (
      <main className="overview-shell">
        <div className="overview-head">
          <div>
            <div className="eyebrow">REPLAY · TIMELINE REVIEW</div>
            <h2>复盘</h2>
          </div>
          <div className="overview-actions">
            <button type="button" className="btn btn-ghost" onClick={onBack}>← 返回牌桌</button>
          </div>
        </div>
        <section className="panel">
          <p className="empty-note">这一局还没有打完一副牌。打完一副后再来复盘。</p>
        </section>
      </main>
    );
  }

  const cur = steps[curStep];
  const st = cur.state;
  const actionText = cur.action === null
    ? '开局（进贡后）'
    : cur.action.kind === 'pass'
      ? `${seatLabel(cur.seat as Seat)} 过牌`
      : `${seatLabel(cur.seat as Seat)} 出 ${playLabel(cur.action.cards, record.level)}`;

  return (
    <main className="overview-shell">
      <div className="overview-head">
        <div>
          <div className="eyebrow">REPLAY · TIMELINE REVIEW</div>
          <h2>复盘</h2>
        </div>
        <div className="overview-actions">
          <button type="button" className="btn btn-ghost" onClick={onBack}>← 返回牌桌</button>
        </div>
      </div>

      <section className="panel ai-panel">
        <div className="panel-head">
          <span className="eyebrow">AI 教练 · DeepSeek</span>
          <span className="eyebrow">{aiSettings.apiKey ? 'API Key 已填（本机）' : '未填 API Key'}</span>
        </div>
        <div className="ai-config">
          <input
            type="password"
            className="ai-input"
            aria-label="DeepSeek API Key"
            placeholder="填入 DeepSeek API Key（sk-…）"
            value={aiSettings.apiKey}
            onChange={(e) => setAiSettings({ apiKey: e.target.value })}
            onBlur={() => saveAiSettings(aiSettings)}
          />
          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => saveAiSettings(aiSettings)}
          >
            保存 Key
          </button>
          <span className="ai-note">
            只存在本机 localStorage · 浏览器直连 api.deepseek.com · 模型 deepseek-flash。
            填好 Key 后，点任意一条决策的「AI 分析这一步」，或右上「AI 整体复盘」。
          </span>
        </div>
      </section>

      <section className="panel">
        <div className="panel-head">
          <span className="eyebrow">选择对局 · 副</span>
          <div className="toolbar">
            <select
              className="select"
              aria-label="对局"
              value={gameIdx}
              onChange={(e) => { setGameIdx(Number(e.target.value)); setDealIdx(0); setStepIdx(0); }}
            >
              {ordered.map((g, i) => (
                <option key={g.id} value={i}>
                  {g.mode === 'full' ? '完整一局' : '单副快速'} · {fmtTime(g.startedAt)} · {g.records.length} 副
                </option>
              ))}
            </select>
            <select
              className="select"
              aria-label="副"
              value={dealIdx}
              onChange={(e) => { setDealIdx(Number(e.target.value)); setStepIdx(0); }}
            >
              {records.map((r, i) => (
                <option key={`${r.dealNo}-${i}`} value={i}>
                  第 {r.dealNo} 副 · 级牌 {levelLabel(r.level)} · {TEAM_LABEL[r.result.winnerTeam]}升{r.result.delta}级
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="step-controls">
          <button type="button" className="btn btn-ghost" onClick={() => setStepIdx(0)} disabled={curStep === 0}>⏮ 开局</button>
          <button type="button" className="btn btn-ghost" onClick={() => setStepIdx(Math.max(0, curStep - 1))} disabled={curStep === 0}>◀ 上一步</button>
          <span className="step-count">第 <b>{curStep}</b> / {maxStep} 步</span>
          <button type="button" className="btn btn-ghost" onClick={() => setStepIdx(Math.min(maxStep, curStep + 1))} disabled={curStep === maxStep}>下一步 ▶</button>
          <button type="button" className="btn btn-ghost" onClick={() => setStepIdx(maxStep)} disabled={curStep === maxStep}>结尾 ⏭</button>
        </div>
        <input
          type="range"
          min={0}
          max={maxStep}
          value={curStep}
          onChange={(e) => setStepIdx(Number(e.target.value))}
          className="step-range"
          aria-label="时间轴"
        />

        <div className="replay-state">
          <div className="replay-line">
            <span className="eyebrow">第 {st.trickNo} 圈</span>
            <span className="replay-counts">
              {([0, 1, 2, 3] as Seat[]).map((s) => `${seatLabel(s)} ${st.hands[s].length}`).join(' · ')}
            </span>
          </div>
          <div className="replay-action">{actionText}</div>
          <div className="replay-trick">
            {st.lastPlay ? (
              <>
                <span className="trick-who">{seatLabel(st.lastPlay.seat)} 出的 {COMBO_LABEL[st.lastPlay.desc.type]}</span>
                <CardsStack cards={st.lastPlay.cards} level={record.level} />
              </>
            ) : (
              <span className="trick-empty">
                {st.ended ? '本副结束' : `等待 ${seatLabel(st.turn)} 领出`}
              </span>
            )}
          </div>
          {st.finished.length > 0 && (
            <div className="replay-finished">
              已出完：{st.finished.map((s, i) => `${RANK_NAME[i]} ${seatLabel(s)}`).join(' · ')}
            </div>
          )}
          <div className="replay-hand-block">
            <span className="eyebrow">你此刻手牌 · {st.hands[0].length} 张</span>
            <div className="replay-hand">
              {st.hands[0].length > 0
                ? <CardsStack cards={st.hands[0]} level={record.level} />
                : <span className="trick-empty">已出完</span>}
            </div>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-head">
          <span className="eyebrow">逐手评价 · 你的决策</span>
          <div className="toolbar">
            <span className="eyebrow">{matchedCount} / {reviews.length} 与 AI 建议一致</span>
            <button type="button" className="btn btn-ghost" onClick={analyzeDeal} disabled={aiBusy}>
              AI 整体复盘
            </button>
          </div>
        </div>
        {reviews.length === 0 ? (
          <p className="empty-note">这一副里没有你的决策记录。</p>
        ) : (
          <ul className="review-list">
            {reviews.map((rv) => (
              <li key={rv.actionIndex} className={`review-item${rv.matched ? ' ok' : ' warn'}`}>
                <button
                  type="button"
                  className="review-jump"
                  onClick={() => setStepIdx(Math.min(maxStep, rv.stepIndex))}
                >
                  <span className="review-no">#{rv.actionIndex + 1}</span>
                  <span className="review-trick">第 {rv.trickNo} 圈</span>
                  <span className="review-mine">{mineText(rv.mine, record.level)}</span>
                  <span className={`combo-eval-badge ${rv.matched ? 'ok' : 'warn'}`}>
                    {rv.matched ? '与建议一致' : '可优化'}
                  </span>
                </button>
                {!rv.matched && (
                  <div className="review-suggest">
                    建议：{suggestionText(rv.suggestion, record.level)}
                    {rv.legalPlays > 0 && (
                      <span className="review-legal">（当时可压 {rv.legalPlays} 种）</span>
                    )}
                  </div>
                )}
                <div className="review-tools">
                  <button
                    type="button"
                    className="link-btn tiny"
                    onClick={() => analyzeDecision(rv)}
                    disabled={aiBusy}
                  >
                    AI 分析这一步 →
                  </button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </section>

      {(aiOutput || aiError) && (
        <section className="panel ai-result-panel" ref={aiOutRef}>
          <div className="panel-head">
            <span className="eyebrow">
              AI 分析{aiOutput?.label ? ` · ${aiOutput.label}` : ''}{aiBusy ? ' · 分析中…' : ''}
            </span>
            <div className="toolbar">
              {aiBusy
                ? <button type="button" className="btn btn-ghost" onClick={stopAi}>停止</button>
                : (
                  <button
                    type="button"
                    className="btn btn-ghost"
                    onClick={() => { setAiOutput(null); setAiError(null); }}
                  >
                    关闭
                  </button>
                )}
            </div>
          </div>
          {aiError && <p className="warn-line">{aiError}</p>}
          {aiOutput && aiOutput.text !== '' && <div className="ai-result">{aiOutput.text}</div>}
          {aiBusy && !aiOutput?.text && <p className="empty-note">DeepSeek（deepseek-flash）正在分析…</p>}
        </section>
      )}
    </main>
  );
}
