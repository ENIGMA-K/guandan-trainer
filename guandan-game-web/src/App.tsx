// 掼蛋全局训练 — 应用主体：视图切换 / 游戏状态机 / AI 回合驱动 / 持久化

import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import type { AiPolicy, GameMode, GameState, Seat } from '../../guandan-core/src/game/types';
import {
  newGame, applyGameAction, startNextDeal, submitReturn, aiAct,
} from '../../guandan-core/src/game/game';
import type { AiAction } from '../../guandan-core/src/game/ai';
import { learnedAction } from '../../guandan-core/src/game/aiLearned';
import { aiViewOf } from '../../guandan-core/src/game/aiView';
import { reviewDecisions } from '../../guandan-core/src/game/replay';
import Table from './Table';
import Replay from './Replay';
import Overview from './Overview';
import {
  clearStore, loadStore, saveStore, loadPrefs, savePrefs,
  type DealHistoryEntry, type Prefs, type Store, type StoredGame,
} from './storage';
import { SIDE_PAD_OPTIONS, SEAT_NAME, TEAM_LABEL, cardsText, levelLabel } from './labels';
import './styles.css';

type View = 'table' | 'replay' | 'overview';

interface SessionMeta {
  readonly id: string;
  readonly startedAt: number;
}

function freshSession(): SessionMeta {
  return { id: `g${Date.now()}-${Math.floor(Math.random() * 1e6)}`, startedAt: Date.now() };
}

/** 位次 AI 策略：aiKind=learned 时只有勾选的 learnedSeats 用学习型，其余位次仍启发式 */
function policyForSeat(prefs: Prefs, seat: Seat): AiPolicy {
  if (prefs.aiKind !== 'learned') return 'heuristic';
  return prefs.learnedSeats.includes(seat) ? 'learned' : 'heuristic';
}

export default function App() {
  const [view, setView] = useState<View>('table');
  const [session, setSession] = useState<SessionMeta>(() => freshSession());
  const [game, setGame] = useState<GameState>(() => newGame({ mode: 'full' }));
  const [store, setStore] = useState<Store>(() => loadStore());
  const [selected, setSelected] = useState<ReadonlySet<string>>(() => new Set<string>());
  const [message, setMessage] = useState<string | null>(null);
  const [hint, setHint] = useState<AiAction | null>(null);
  const [prefs, setPrefs] = useState<Prefs>(() => loadPrefs());
  const recordedRef = useRef<string>('');

  // ── AI 回合驱动：非人类座位时延迟自动出牌 ──
  useEffect(() => {
    if (game.phase !== 'playing' || !game.deal) return;
    if (game.deal.turn === 0) return;
    const timer = window.setTimeout(() => {
      setGame((prev) => {
        if (prev.phase !== 'playing' || !prev.deal || prev.deal.turn === 0) return prev;
        return aiAct(prev, policyForSeat(prefs, prev.deal.turn));
      });
    }, 620);
    return () => window.clearTimeout(timer);
  }, [game, prefs]);

  // ── 一副结束时写入统计 / 复盘存档 ──
  useEffect(() => {
    if (game.phase !== 'deal-end' && game.phase !== 'game-end') return;
    const rec = game.records[game.records.length - 1];
    if (!rec) return;
    const key = `${session.id}:${rec.dealNo}`;
    if (recordedRef.current === key) return;
    recordedRef.current = key;

    const reviews = reviewDecisions(rec);
    const decisions = reviews.length;
    const matched = reviews.filter((r) => r.matched).length;

    setStore((prev) => {
      const entry: DealHistoryEntry = {
        at: Date.now(),
        mode: game.mode,
        dealNo: rec.dealNo,
        level: rec.level,
        winnerTeam: rec.result.winnerTeam,
        delta: rec.result.delta,
        overA: rec.result.overA,
        levelsAfter: [rec.result.levelsAfter[0], rec.result.levelsAfter[1]],
        order: [...rec.result.order],
        decisions,
        matched,
      };
      const isNewGameEnd = game.phase === 'game-end'
        && !prev.games.some((g) => g.id === session.id && g.endedAt !== null);
      const totals = {
        fullGames: prev.totals.fullGames + (isNewGameEnd ? 1 : 0),
        fullWins: prev.totals.fullWins + (isNewGameEnd && game.winner === 0 ? 1 : 0),
      };
      const gameRec: StoredGame = {
        id: session.id,
        mode: game.mode,
        startedAt: session.startedAt,
        endedAt: game.phase === 'game-end' || game.mode === 'single' ? Date.now() : null,
        winner: game.winner,
        records: game.records,
      };
      const others = prev.games.filter((g) => g.id !== session.id);
      const next: Store = {
        version: 1,
        history: [...prev.history, entry].slice(-200),
        games: [...others, gameRec].slice(-3),
        totals,
      };
      saveStore(next);
      return next;
    });
  }, [game, session]);

  function handleNewGame(mode: GameMode, singleLevel?: number): void {
    setGame(newGame({ mode, singleLevel }));
    setSession(freshSession());
    setSelected(new Set());
    setMessage(null);
    setHint(null);
    setView('table');
  }

  function handleRestart(): void {
    handleNewGame(game.mode, game.mode === 'single' ? (game.singleLevel ?? undefined) : undefined);
  }

  function handleToggle(id: string): void {
    const myPlayTurn = game.phase === 'playing' && game.deal?.turn === 0;
    const myReturn = game.phase === 'tribute' && game.tribute?.pendingReturns[0]?.from === 0;
    if (!myPlayTurn && !myReturn) return;
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
    setMessage(null);
    setHint(null);
  }

  function handleClearSelect(): void {
    setSelected(new Set());
  }

  function handlePlay(): void {
    if (game.phase !== 'playing' || !game.deal || game.deal.turn !== 0) return;
    const cards = game.deal.hands[0].filter((c) => selected.has(c.id));
    if (cards.length === 0) {
      setMessage('先选要出的牌');
      return;
    }
    const res = applyGameAction(game, { kind: 'play', cards });
    if (res.error) {
      setMessage(res.error);
      return;
    }
    setGame(res.game);
    setSelected(new Set());
    setMessage(null);
    setHint(null);
  }

  function handlePass(): void {
    if (game.phase !== 'playing' || !game.deal || game.deal.turn !== 0) return;
    const res = applyGameAction(game, { kind: 'pass' });
    if (res.error) {
      setMessage(res.error);
      return;
    }
    setGame(res.game);
    setSelected(new Set());
    setMessage(null);
    setHint(null);
  }

  function handleHint(): void {
    if (game.phase !== 'playing' || !game.deal || game.deal.turn !== 0) return;
    const ctx = { level: game.deal.level, variantId: 'official' };
    const act = learnedAction(aiViewOf(game.deal, 0), ctx);
    setHint(act);
    if (act.kind === 'play') setSelected(new Set(act.cards.map((c) => c.id)));
    else setSelected(new Set());
    setMessage(null);
  }

  function handleReturn(): void {
    if (game.phase !== 'tribute' || !game.tribute) return;
    const ids = [...selected];
    if (ids.length !== 1) {
      setMessage('选一张要还贡的牌');
      return;
    }
    const res = submitReturn(game, ids[0]);
    if (res.error) {
      setMessage(res.error);
      return;
    }
    setGame(res.game);
    setSelected(new Set());
    setMessage(null);
    setHint(null);
  }

  function handleNextDeal(): void {
    setGame((g) => startNextDeal(g));
    setSelected(new Set());
    setMessage(null);
    setHint(null);
  }

  function handleClearStore(): void {
    clearStore();
    setStore(loadStore());
  }

  function handleSidePad(v: number): void {
    const next: Prefs = { ...prefs, sidePad: v };
    setPrefs(next);
    savePrefs(next);
  }

  function handleAiKind(v: AiPolicy): void {
    const next: Prefs = { ...prefs, aiKind: v };
    setPrefs(next);
    savePrefs(next);
  }

  function handleLearnedSeat(seat: Seat, on: boolean): void {
    const cur = new Set<Seat>(prefs.learnedSeats);
    if (on) cur.add(seat);
    else cur.delete(seat);
    const next: Prefs = { ...prefs, learnedSeats: [...cur].sort((a, b) => a - b) };
    setPrefs(next);
    savePrefs(next);
  }

  const hintText = useMemo(() => {
    if (!hint || game.phase !== 'playing' || !game.deal) return null;
    if (hint.kind === 'pass') return 'AI 建议：过牌';
    return `AI 建议：出 ${cardsText(hint.cards, game.deal.level)}`;
  }, [hint, game]);

  const currentLevel = game.deal?.level ?? game.tribute?.level ?? game.levels[game.levelOwner];

  return (
    <div
      className={`app-shell view-${view}`}
      style={{ '--side-pad': `${prefs.sidePad}px` } as CSSProperties}
    >
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden>⧗</span>
          <div>
            <div className="eyebrow">GUANDAN · FULL GAME TRAINING</div>
            <h1>
              {view === 'overview' ? '掼蛋全局 · 水平总览' : view === 'replay' ? '掼蛋全局 · 复盘' : '掼蛋全局训练'}
            </h1>
          </div>
        </div>
        <div className="topbar-right">
          <nav className="view-tabs" aria-label="视图切换">
            <button type="button" className={`view-tab${view === 'table' ? ' active' : ''}`} onClick={() => setView('table')}>牌桌</button>
            <button type="button" className={`view-tab${view === 'replay' ? ' active' : ''}`} onClick={() => setView('replay')}>复盘</button>
            <button type="button" className={`view-tab${view === 'overview' ? ' active' : ''}`} onClick={() => setView('overview')}>总览</button>
          </nav>
          <span className="rule-chip">官方规则 2022</span>
          <span className="rule-chip accent">夜间模式</span>
        </div>
      </header>

      {view === 'replay' ? (
        <Replay games={store.games} onBack={() => setView('table')} />
      ) : view === 'overview' ? (
        <Overview
          store={store}
          sidePad={prefs.sidePad}
          onSidePad={handleSidePad}
          onBack={() => setView('table')}
          onClear={handleClearStore}
        />
      ) : (
        <main className="workspace">
          <section className="main-col">
            <Table
              game={game}
              selected={selected}
              message={message}
              hintText={hintText}
              onToggle={handleToggle}
              onClearSelect={handleClearSelect}
              onPlay={handlePlay}
              onPass={handlePass}
              onHint={handleHint}
              onReturn={handleReturn}
              onNextDeal={handleNextDeal}
              onRestart={handleRestart}
              onNewGame={handleNewGame}
              onGoReplay={() => setView('replay')}
            />
          </section>

          <aside className="side-col">
            <div className="panel stats-panel">
              <div className="panel-head">
                <span className="eyebrow">本局进程</span>
                <span className="eyebrow">{game.mode === 'full' ? 'FULL GAME' : 'SINGLE DEAL'}</span>
              </div>
              <div className="stat-grid">
                <div className="stat"><span className="stat-label">我方级数</span><span className="stat-value">{levelLabel(game.levels[0])}</span></div>
                <div className="stat"><span className="stat-label">对方级数</span><span className="stat-value">{levelLabel(game.levels[1])}</span></div>
                <div className="stat"><span className="stat-label">已打副数</span><span className="stat-value">{game.records.length}</span></div>
                <div className="stat"><span className="stat-label">本副级牌</span><span className="stat-value">{levelLabel(currentLevel)}</span></div>
              </div>

              {game.records.length > 0 && (
                <ul className="recent-list">
                  {game.records.slice(-5).reverse().map((r) => (
                    <li key={`${r.dealNo}-${r.level}`}>
                      <span className="recent-time">第 {r.dealNo} 副</span>
                      <span className={`recent-result ${r.result.winnerTeam === 0 ? 'ok' : 'bad'}`}>
                        {TEAM_LABEL[r.result.winnerTeam]} 升 {r.result.delta}
                      </span>
                      <span className="recent-hands">级牌 {levelLabel(r.level)}</span>
                    </li>
                  ))}
                </ul>
              )}

              <div className="stat-panel-links">
                <button type="button" className="link-btn" onClick={() => setView('replay')}>查看复盘 →</button>
                <button type="button" className="link-btn" onClick={() => setView('overview')}>水平总览 →</button>
              </div>
            </div>

            <div className="panel side-help">
              <div className="panel-head"><span className="eyebrow">提示</span></div>
              <ul className="guide-list">
                <li>你坐 <b>南</b>（下方）。逆时针：你 → 下家 → 搭档 → 上家。</li>
                <li>点手牌选中，点「出牌」打出；不想跟就点「过牌」。</li>
                <li>拿不准时点「提示」，会给出 AI 建议（并自动选中）。</li>
                <li>打完一副点「看复盘」：时间轴回放 + 逐手建议。</li>
                <li>手机横版自动<b>全屏牌桌</b>；转回竖屏恢复导航。</li>
              </ul>

              <label className="pad-setting">
                <span className="pad-setting-label">
                  页面侧边距
                  <span className="pad-setting-sub">防手机刘海遮挡</span>
                </span>
                <select
                  className="select narrow"
                  aria-label="页面侧边距"
                  value={prefs.sidePad}
                  onChange={(e) => handleSidePad(Number(e.target.value))}
                >
                  <option value={0}>默认</option>
                  {SIDE_PAD_OPTIONS.map((v) => (
                    <option key={v} value={v}>{v}px</option>
                  ))}
                </select>
              </label>

              <label className="pad-setting">
                <span className="pad-setting-label">
                  AI 强度（三家）
                  <span className="pad-setting-sub">启发式（默认）/ 学习型（DanKS 式）· 复盘建议与提示为学习型</span>
                </span>
                <select
                  className="select narrow"
                  aria-label="AI 强度"
                  value={prefs.aiKind}
                  onChange={(e) => handleAiKind(e.target.value as AiPolicy)}
                >
                  <option value="heuristic">启发式</option>
                  <option value="learned">学习型</option>
                </select>
              </label>

              {prefs.aiKind === 'learned' && (
                <div className="pad-setting">
                  <span className="pad-setting-label">
                    学习型位次
                    <span className="pad-setting-sub">勾选哪几家 AI 用学习型（其余仍启发式）</span>
                  </span>
                  <div className="seat-checks">
                    {([1, 2, 3] as Seat[]).map((s) => (
                      <label key={s} className="seat-check">
                        <input
                          type="checkbox"
                          checked={prefs.learnedSeats.includes(s)}
                          onChange={(e) => handleLearnedSeat(s, e.target.checked)}
                        />
                        {SEAT_NAME[s]}
                      </label>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </aside>
        </main>
      )}
    </div>
  );
}
