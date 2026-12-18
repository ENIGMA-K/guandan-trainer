import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react';
import type { Card, RuleContext, UsageCandidate } from '../../guandan-core/src/types';
import { makeDeck, parseHand } from '../../guandan-core/src/cards';
import { isWildCard, priorityOf, recognize, validateDecomposition, type ValidationError } from '../../guandan-core/src/rule';
import { solve, candidateValue, comboRankSignature, comboSignatureFromCards } from '../../guandan-core/src/solver';
import { evaluate as evaluateDecomp, EVAL_WEIGHTS, computeReturnValue, valueOfEvaluation } from '../../guandan-core/src/evaluate';
import anchorsData from '../../guandan-core/data/anchors.json';
import { COMBO_LABEL, candidateToCards, isRedCard, rankLabel, suitSymbol } from './labels';
import { loadAttempts, saveAttempts, clearAttempts, type AttemptRecord } from './storage';
import { summarize, evaluate as evaluateSummary, summarizeComboEval, ERROR_LABEL } from './stats';
import Overview from './Overview';
import Guide from './Guide';
import ValueBreakdown from './ValueBreakdown';
import './styles.css';

interface Anchor { id: string; level: number; hand: string; expectedMinHands: number; tags: string[] }
const ANCHORS = (anchorsData as { anchors: Anchor[] }).anchors;

type Mode = 'anchor' | 'random10' | 'random13' | 'random27';

interface Exercise {
  id: string;
  hand: Card[];
  level: number;
  sourceLabel: string;
  title: string;
}

interface GroupState { id: number; cardIds: string[] }

interface FeedbackState {
  valid: boolean;
  errors: readonly ValidationError[];
  hands: number;
  minHands?: number;
  isOptimal?: boolean;
  gap?: number;
  solutions?: readonly (readonly UsageCandidate[])[];
  truncated?: boolean;
  elapsedMs: number;
  autoSingles?: number;
  myGroups?: Card[][];
  myValue?: number;
  optValue?: number;
  valueGap?: number;
  myScore?: number;
  bestScore?: number;
  scoreGap?: number;
  comboEvals?: Array<{ type: string; inOptimal: boolean }>;
  minHandsSolutions?: readonly (readonly UsageCandidate[])[];
  returnValue?: number;
  startersWithReturn?: number;
  startersWithoutReturn?: number;
  groupBaseValue?: number;
  residueValue?: number;
}

function shuffle<T>(arr: readonly T[]): T[] {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function buildExercise(mode: Mode, prevId?: string): Exercise {
  if (mode === 'anchor') {
    const pool = ANCHORS.filter((a) => `anchor-${a.id}` !== prevId);
    const pick = pool[Math.floor(Math.random() * pool.length)] ?? ANCHORS[0];
    return {
      id: `anchor-${pick.id}`,
      hand: parseHand(pick.hand),
      level: pick.level,
      sourceLabel: `锚点题库 · ${pick.id}`,
      title: pick.tags.join(' / '),
    };
  }
  const n = mode === 'random10' ? 10 : mode === 'random13' ? 13 : 27;
  const level = 2 + Math.floor(Math.random() * 13); // 级牌随机 2..A
  return {
    id: `random${n}-${Date.now()}`,
    hand: shuffle(makeDeck()).slice(0, n),
    level,
    sourceLabel: `随机发牌 · ${n} 张 · 级牌 ${rankLabel(level)}`,
    title: n === 27 ? '完整手牌' : '残局手牌',
  };
}

function cardShort(card: Card): string {
  if (card.suit === 'joker') return rankLabel(card.rank);
  return `${suitSymbol(card.suit)}${rankLabel(card.rank)}`;
}

const SUIT_SORT: Record<string, number> = { spade: 0, heart: 1, club: 2, diamond: 3 };

/** 标准掼蛋手牌顺序：大王 > 小王 > 级牌 > A > K > ... > 2；同点按 ♠♥♣♦ */
function sortForDisplay(cards: readonly Card[], level: number): Card[] {
  return cards.slice().sort((a, b) =>
    (priorityOf(b.rank, level) - priorityOf(a.rank, level)) ||
    ((SUIT_SORT[a.suit] ?? 9) - (SUIT_SORT[b.suit] ?? 9)) ||
    (a.deck - b.deck),
  );
}

function valueOfGroups(groups: readonly (readonly Card[])[], ctx: RuleContext): number {
  return valueOfEvaluation(evaluateDecomp(groups, ctx));
}

function valueOfSolution(sol: readonly UsageCandidate[], ctx: RuleContext): number {
  let v = 0;
  for (const c of sol) v += candidateValue(c, ctx);
  return v + EVAL_WEIGHTS.WRET * computeReturnValue(sol, ctx).returnValue;
}

function JokerArt({ big }: { big: boolean }) {
  if (big) {
    return (
      <svg className="joker-art" viewBox="0 0 64 64" aria-hidden="true">
        <path d="M10 46 L7 22 L21 33 L32 12 L43 33 L57 22 L54 46 Z" fill="currentColor" />
        <rect x="10" y="48" width="44" height="5" rx="2.5" fill="currentColor" />
        <circle cx="32" cy="10" r="3.5" fill="currentColor" />
        <circle cx="7" cy="19" r="3" fill="currentColor" />
        <circle cx="57" cy="19" r="3" fill="currentColor" />
      </svg>
    );
  }
  return (
    <svg className="joker-art" viewBox="0 0 64 64" aria-hidden="true">
      <path d="M42 10 A22 22 0 1 0 54 44 A16 16 0 1 1 42 10 Z" fill="currentColor" />
      <path d="M48 20 L50.5 26 L56.5 26.5 L52 30.5 L53.5 36.5 L48 33 L42.5 36.5 L44 30.5 L39.5 26.5 L45.5 26 Z" fill="currentColor" opacity="0.9" />
    </svg>
  );
}

function MiniFace({ suit, rank, wild }: { suit: string; rank: number; wild?: boolean }) {
  if (wild) return <span className="card mini2 wildface">配</span>;
  const isJoker = suit === 'joker';
  const red = suit === 'heart' || suit === 'diamond';
  return (
    <span className={`card mini2${red ? ' red' : ''}${isJoker ? ' joker' : ''}`}>
      {isJoker ? <span className="card-joker">{rankLabel(rank)}</span> : (
        <>
          <span className="card-rank">{rankLabel(rank)}</span>
          <span className="card-suit">{suitSymbol(suit)}</span>
        </>
      )}
    </span>
  );
}

interface ChartPoint { id: string; gap: number; valueGap: number }

function GapChart({ points }: { points: ChartPoint[] }) {
  if (points.length === 0) return <p className="spark-empty">暂无记录</p>;
  const W = 300;
  const H = 142;
  const padL = 16;
  const padR = 30;
  const padTop = 12;
  const padBottom = 20;
  const plotW = W - padL - padR;
  const plotH = H - padTop - padBottom;
  const maxGap = Math.max(1, ...points.map((p) => p.gap));
  const maxVal = Math.max(1, ...points.map((p) => Math.abs(p.valueGap)));
  const step = points.length > 1 ? plotW / (points.length - 1) : 0;
  const x = (i: number): number => (points.length === 1 ? padL + plotW / 2 : padL + i * step);
  const yGap = (v: number): number => padTop + plotH * (1 - v / maxGap);
  const midY = padTop + plotH / 2;
  const yVal = (v: number): number => midY - (v / maxVal) * (plotH / 2);
  const gapLine = points.map((p, i) => `${x(i)},${yGap(p.gap)}`).join(' ');
  const valLine = points.map((p, i) => `${x(i)},${yVal(p.valueGap)}`).join(' ');

  const gapTicks = [...new Set([0, Math.round(maxGap / 2), maxGap])].filter((v) => v >= 0 && v <= maxGap);
  const valTicks = [-maxVal, 0, maxVal];
  const xTickIdx = [...new Set([0, points.length - 1])];

  return (
    <svg className="chart-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="最近若干局的手数差与价值差曲线">
      {/* 左轴：手数差（金）  右轴：价值差（青，含负值）  底轴：第 N 次有效提交 */}
      <line x1={padL} x2={padL} y1={padTop} y2={padTop + plotH} className="chart-axis" />
      <line x1={padL + plotW} x2={padL + plotW} y1={padTop} y2={padTop + plotH} className="chart-axis" />
      <line x1={padL} x2={padL + plotW} y1={padTop + plotH} y2={padTop + plotH} className="chart-axis" />
      {gapTicks.map((v) => (
        <g key={`g${v}`}>
          <line x1={padL - 3} x2={padL} y1={yGap(v)} y2={yGap(v)} className="chart-axis" />
          <text x={padL - 5} y={yGap(v) + 3} textAnchor="end" className="chart-tick chart-tick-gap">{v}</text>
        </g>
      ))}
      {valTicks.map((v) => (
        <g key={`v${v}`}>
          <line x1={padL + plotW} x2={padL + plotW + 3} y1={yVal(v)} y2={yVal(v)} className="chart-axis" />
          <text x={padL + plotW + 5} y={yVal(v) + 3} textAnchor="start" className="chart-tick chart-tick-val">{v > 0 ? `+${v}` : v}</text>
        </g>
      ))}
      {xTickIdx.map((i) => (
        <text key={`x${i}`} x={x(i)} y={H - 5} textAnchor="middle" className="chart-tick">{i + 1}</text>
      ))}
      <line x1={padL} x2={padL + plotW} y1={midY} y2={midY} className="chart-zero" />
      <polyline points={gapLine} className="chart-line-gap" />
      <polyline points={valLine} className="chart-line-val" />
      {points.map((p, i) => (
        <g key={p.id}>
          <circle cx={x(i)} cy={yGap(p.gap)} r="1.7" className="chart-dot-gap"><title>{`手数差 ${p.gap}`}</title></circle>
          <circle cx={x(i)} cy={yVal(p.valueGap)} r="1.7" className="chart-dot-val"><title>{`价值差 ${p.valueGap}`}</title></circle>
        </g>
      ))}
    </svg>
  );
}

function formatError(e: ValidationError, idToCard: Map<string, Card>): string {
  const names = (e.cardIds ?? []).map((id) => {
    const c = idToCard.get(id);
    return c ? cardShort(c) : '?';
  }).join(' ');
  switch (e.code) {
    case 'uncovered-card': return `还有 ${e.cardIds?.length ?? 0} 张牌未归组${names ? `：${names}` : ''}`;
    case 'duplicate-card': return `有牌被重复归组${names ? `：${names}` : ''}`;
    case 'unknown-card': return '出现了不属于手牌的牌';
    case 'invalid-combo': return `第 ${(e.comboIndex ?? 0) + 1} 手不是合法牌型${names ? `：${names}` : ''}`;
    default: return e.message;
  }
}

export default function App() {
  const [mode, setMode] = useState<Mode>('anchor');
  const [exercise, setExercise] = useState<Exercise>(() => buildExercise('anchor'));
  const [groups, setGroups] = useState<GroupState[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [feedback, setFeedback] = useState<FeedbackState | null>(null);
  const [solving, setSolving] = useState(false);
  const [attempts, setAttempts] = useState<AttemptRecord[]>(() => loadAttempts());
  const [startedAt, setStartedAt] = useState<number>(() => Date.now());
  const [questionNo, setQuestionNo] = useState(1);
  const [view, setView] = useState<'train' | 'overview' | 'guide'>('train');
  const groupSeq = useRef(1);
  const dragRef = useRef<{ active: boolean; target: boolean }>({ active: false, target: false });
  const lastPointerDownRef = useRef(0);

  const ctx: RuleContext = useMemo(() => ({ level: exercise.level, variantId: 'official' }), [exercise.level]);
  const handById = useMemo(() => new Map(exercise.hand.map((c) => [c.id, c])), [exercise]);
  const groupedIds = useMemo(() => {
    const s = new Set<string>();
    for (const g of groups) for (const id of g.cardIds) s.add(id);
    return s;
  }, [groups]);
  const ungrouped = exercise.hand.filter((c) => !groupedIds.has(c.id));
  const displayHand = sortForDisplay(ungrouped, exercise.level);

  useEffect(() => { saveAttempts(attempts); }, [attempts]);
  useEffect(() => {
    const end = () => { dragRef.current.active = false; };
    window.addEventListener('pointerup', end);
    window.addEventListener('pointercancel', end);
    return () => {
      window.removeEventListener('pointerup', end);
      window.removeEventListener('pointercancel', end);
    };
  }, []);

  const summary = useMemo(() => summarize(attempts), [attempts]);
  const verdict = useMemo(() => evaluateSummary(summary), [summary]);
  const chartPoints = useMemo(
    () => attempts.filter((a) => a.valid).slice(-8).map((a) => ({ id: a.id, gap: a.gap, valueGap: a.valueGap ?? 0 })),
    [attempts],
  );
  const comboEvalStats = useMemo(() => summarizeComboEval(attempts), [attempts]);

  function startExercise(nextMode: Mode = mode) {
    const ex = buildExercise(nextMode, exercise.id);
    setExercise(ex);
    setGroups([]);
    setSelected(new Set());
    setFeedback(null);
    setSolving(false);
    setStartedAt(Date.now());
    setQuestionNo((n) => n + 1);
  }

  function handleModeChange(v: Mode) { setMode(v); startExercise(v); }

  function toggleCard(id: string) {
    if (solving) return;
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
    setFeedback(null);
  }

  function applySelect(id: string, on: boolean) {
    setSelected((prev) => {
      const has = prev.has(id);
      if (has === on) return prev;
      const next = new Set(prev);
      if (on) next.add(id);
      else next.delete(id);
      return next;
    });
  }

  function handleCardPointerDown(e: ReactPointerEvent<HTMLButtonElement>, id: string) {
    if (solving) return;
    // 触屏：不拦截 pointerdown → 手指横向滑动可以滚动整排手牌；点按仍走 onClick 选择
    if (e.pointerType && e.pointerType !== 'mouse') return;
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    lastPointerDownRef.current = Date.now();
    const target = !selected.has(id);
    dragRef.current = { active: true, target };
    applySelect(id, target);
    setFeedback(null);
  }

  function handleHandPointerMove(e: ReactPointerEvent<HTMLDivElement>) {
    if (!dragRef.current.active || solving) return;
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const cardEl = el ? (el.closest('[data-card-id]') as HTMLElement | null) : null;
    const id = cardEl?.dataset.cardId;
    if (id) applySelect(id, dragRef.current.target);
  }

  function makeGroup() {
    if (solving || selected.size === 0) return;
    const cardIds = displayHand.filter((c) => selected.has(c.id)).map((c) => c.id);
    setGroups((prev) => [...prev, { id: groupSeq.current++, cardIds }]);
    setSelected(new Set());
    setFeedback(null);
  }

  function removeFromGroup(groupId: number, cardId: string) {
    if (solving) return;
    setGroups((prev) =>
      prev
        .map((g) => (g.id === groupId ? { ...g, cardIds: g.cardIds.filter((id) => id !== cardId) } : g))
        .filter((g) => g.cardIds.length > 0),
    );
    setFeedback(null);
  }

  function dissolveGroup(groupId: number) {
    if (solving) return;
    setGroups((prev) => prev.filter((g) => g.id !== groupId));
    setFeedback(null);
  }

  function resetAll() {
    if (solving) return;
    setGroups([]);
    setSelected(new Set());
    setFeedback(null);
  }

  async function handleSubmit() {
    if (solving) return;
    const myGroups: Card[][] = [
      ...groups.map((g) => sortForDisplay(g.cardIds.map((id) => handById.get(id)!), exercise.level)),
      ...displayHand.map((c) => [c]),
    ];
    if (myGroups.length === 0) return;
    const autoSingles = displayHand.length;
    const errs = validateDecomposition(exercise.hand, myGroups, ctx);
    const elapsedMs = Date.now() - startedAt;
    const hands = myGroups.length;

    if (errs.length > 0) {
      const rec: AttemptRecord = {
        id: `${Date.now()}-r`,
        exerciseId: exercise.id,
        timestamp: Date.now(),
        valid: false,
        hands,
        optimalHands: 0,
        gap: 0,
        elapsedMs,
        isOptimal: false,
        errorTags: [...new Set(errs.map((e) => e.code))],
      };
      setAttempts((prev) => [...prev, rec]);
      setFeedback({ valid: false, errors: errs, hands, elapsedMs });
      return;
    }

    setSolving(true);
    await new Promise<void>((resolve) => { requestAnimationFrame(() => resolve()); });
    const res = solve(exercise.hand, ctx, { k: 5, timeoutMs: 30000, objective: 'score' });
    setSolving(false);
    const gap = hands - res.minHands;
    const ev = evaluateDecomp(myGroups, ctx);
    const myValue = valueOfGroups(myGroups, ctx);
    const solScore = (sol: readonly UsageCandidate[]): number => valueOfSolution(sol, ctx) - EVAL_WEIGHTS.WH * sol.length;
    const rankedSolutions = [...res.solutions].sort((a, b) => solScore(b) - solScore(a));
    // 同时展示「手数最少」方案（若综合分最优方案本身已是最少手数则直接复用）
    let minHandsSolutions: readonly (readonly UsageCandidate[])[] = rankedSolutions.filter((s) => s.length === res.minHands).slice(0, 2);
    if (minHandsSolutions.length === 0) {
      const minRes = solve(exercise.hand, ctx, { k: 3, timeoutMs: 30000, objective: 'hands', secondary: 'value' });
      minHandsSolutions = [...minRes.solutions].sort((a, b) => solScore(b) - solScore(a)).slice(0, 2);
    }
    const optValue = rankedSolutions[0] ? valueOfSolution(rankedSolutions[0], ctx) : myValue;
    const valueGap = optValue - myValue;
    const myScore = myValue - EVAL_WEIGHTS.WH * hands;
    const bestScore = rankedSolutions[0] ? solScore(rankedSolutions[0]) : myScore;
    const scoreGap = bestScore - myScore;
    const isOptimal = scoreGap <= 0;
    const errorTags: string[] = [];
    if (scoreGap > 0) errorTags.push(gap > 0 ? 'suboptimal' : 'low-value');
    // 逐手评价：我的每一手是否出现在某条最优解中（花色无关语义签名）
    const optimalSigs = new Set<string>();
    for (const sol of rankedSolutions) for (const c of sol) optimalSigs.add(comboRankSignature(c));
    const comboEvals = myGroups.map((grp) => {
      const recog = recognize(grp, ctx);
      const best = recog.length ? recog.reduce((a, b) => (a.power >= b.power ? a : b)) : null;
      const sig = comboSignatureFromCards(grp, ctx);
      return { type: best?.type ?? 'single', inOptimal: sig !== null && optimalSigs.has(sig) };
    });
    const rec: AttemptRecord = {
      id: `${Date.now()}-v`,
      exerciseId: exercise.id,
      timestamp: Date.now(),
      valid: true,
      hands,
      optimalHands: res.minHands,
      gap,
      valueGap,
      elapsedMs,
      isOptimal,
      errorTags,
      comboEvals,
    };
    setAttempts((prev) => [...prev, rec]);
    setFeedback({
      valid: true, errors: [], hands, minHands: res.minHands, isOptimal, gap,
      solutions: rankedSolutions, truncated: res.truncated, elapsedMs,
      autoSingles, myGroups, myValue, optValue, valueGap, myScore, bestScore, scoreGap,
      comboEvals,
      returnValue: ev.returnValue,
      startersWithReturn: ev.startersWithReturn,
      startersWithoutReturn: ev.startersWithoutReturn,
      groupBaseValue: ev.groupBaseValue,
      residueValue: ev.residueValue,
      minHandsSolutions,
    });
  }

  function handleClearHistory() {
    clearAttempts();
    setAttempts([]);
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden>⧗</span>
          <div>
            <div className="eyebrow">GUANDAN · HAND DECOMPOSITION</div>
            <h1>{view === 'overview' ? '掼蛋拆牌 · 水平总览' : view === 'guide' ? '掼蛋拆牌 · 口算速查' : '掼蛋拆牌训练'}</h1>
          </div>
        </div>
        <div className="topbar-right">
          <nav className="view-tabs" aria-label="视图切换">
            <button type="button" className={`view-tab${view === 'train' ? ' active' : ''}`} onClick={() => setView('train')}>训练台</button>
            <button type="button" className={`view-tab${view === 'overview' ? ' active' : ''}`} onClick={() => setView('overview')}>水平总览</button>
            <button type="button" className={`view-tab${view === 'guide' ? ' active' : ''}`} onClick={() => setView('guide')}>口算速查</button>
          </nav>
          <span className="rule-chip">官方规则 2022</span>
          <span className="rule-chip accent">夜间模式</span>
        </div>
      </header>

      {view === 'overview' ? (
        <Overview attempts={attempts} onBack={() => setView('train')} onClear={handleClearHistory} />
      ) : view === 'guide' ? (
        <Guide onBack={() => setView('train')} />
      ) : (
      <main className="workspace">
        <section className="main-col">
          <div className="panel question-panel">
            <div className="panel-head">
              <span className="eyebrow">第 {questionNo} 题 · {exercise.sourceLabel}</span>
              <div className="toolbar">
                <select aria-label="题源" value={mode} onChange={(e) => handleModeChange(e.target.value as Mode)} className="select">
                  <option value="anchor">锚点题库（10 题）</option>
                  <option value="random10">随机 10 张</option>
                  <option value="random13">随机 13 张</option>
                  <option value="random27">随机 27 张</option>
                </select>
                <button type="button" className="btn btn-ghost" onClick={() => startExercise()} disabled={solving}>新题</button>
              </div>
            </div>

            <div className="question-meta">
              <span className="meta-chip">级牌 <b>{rankLabel(exercise.level)}</b></span>
              <span className="meta-chip">手牌 <b>{exercise.hand.length}</b> 张</span>
              <span className="meta-chip accent">{exercise.title}</span>
              {exercise.hand.some((c) => isWildCard(c, ctx)) && <span className="meta-chip gold">含逢人配</span>}
            </div>

            <div className="hand stack" aria-label="待分配的手牌" onPointerMove={handleHandPointerMove}>
              {displayHand.map((c) => {
                const red = isRedCard(c);
                const wild = isWildCard(c, ctx);
                const isJoker = c.suit === 'joker';
                return (
                  <button
                    key={c.id}
                    type="button"
                    data-card-id={c.id}
                    onPointerDown={(e) => handleCardPointerDown(e, c.id)}
                    onClick={() => { if (Date.now() - lastPointerDownRef.current < 400) return; toggleCard(c.id); }}
                    aria-pressed={selected.has(c.id)}
                    className={`card${red ? ' red' : ''}${wild ? ' wild' : ''}${isJoker ? ' joker' : ''}${selected.has(c.id) ? ' selected' : ''}`}
                  >
                    {isJoker ? (
                      <>
                        <JokerArt big={c.rank === 16} />
                        <span className="card-joker">{rankLabel(c.rank)}</span>
                      </>
                    ) : (
                      <>
                        <span className="card-rank">{rankLabel(c.rank)}</span>
                        <span className="card-suit">{suitSymbol(c.suit)}</span>
                      </>
                    )}
                    {wild && <span className="wild-tag">配</span>}
                  </button>
                );
              })}
              {ungrouped.length === 0 && <span className="hand-empty">所有手牌都分好组了</span>}
            </div>

            <div className="actions">
              <button type="button" className="btn btn-primary" onClick={makeGroup} disabled={selected.size === 0 || solving}>组成一手</button>
              <button type="button" className="btn btn-ghost" onClick={() => setSelected(new Set())} disabled={selected.size === 0 || solving}>清空选择</button>
              <button type="button" className="btn btn-ghost" onClick={resetAll} disabled={groups.length === 0 || solving}>全部打散</button>
              <span className="action-hint">点手牌选中 → 组成一手；点分组里的牌可移回手牌</span>
            </div>
          </div>

          <div className="panel groups-panel">
            <div className="panel-head">
              <span className="eyebrow">你的拆法 · {groups.length} 手</span>
              <span className="eyebrow">点牌可移回</span>
            </div>
            {groups.length === 0 ? (
              <p className="empty-note">还没有分组。选几张牌，点「组成一手」开始拆牌。</p>
            ) : (
              <div className="solution-row my-groups-row">
                {groups.map((g, gi) => {
                  const cards = sortForDisplay(g.cardIds.map((id) => handById.get(id)!), exercise.level);
                  const recog = recognize(cards, ctx);
                  const best = recog.length ? recog.reduce((a, b) => (a.power >= b.power ? a : b)) : null;
                  const label = best ? COMBO_LABEL[best.type] : '未成牌型';
                  const valid = best !== null;
                  return (
                    <div className={`combo-unit group-unit${valid ? '' : ' invalid-unit'}`} key={g.id}>
                      <div className="combo-unit-head">
                        <span className={`combo-unit-label${valid ? '' : ' bad'}`}>第 {gi + 1} 手 · {label}</span>
                        <button type="button" className="link-btn tiny" onClick={() => dissolveGroup(g.id)} disabled={solving}>解散</button>
                      </div>
                      <div className="combo-cards-stack">
                        {cards.map((c) => (
                          <button
                            key={c.id}
                            type="button"
                            title="点击移回手牌"
                            className={`card mini2 clickable${isRedCard(c) ? ' red' : ''}${isWildCard(c, ctx) ? ' wild' : ''}${c.suit === 'joker' ? ' joker' : ''}`}
                            onClick={() => removeFromGroup(g.id, c.id)}
                          >
                            {c.suit === 'joker' ? <span className="card-joker">{rankLabel(c.rank)}</span> : (
                              <>
                                <span className="card-rank">{rankLabel(c.rank)}</span>
                                <span className="card-suit">{suitSymbol(c.suit)}</span>
                              </>
                            )}
                          </button>
                        ))}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
            <div className="submit-row">
              <button type="button" className="btn btn-primary btn-lg" onClick={handleSubmit} disabled={solving}>
                {solving ? '计算最优解中…' : '提交拆法'}
              </button>
              {solving && <span className="solving-note">正在搜索最优解，最多约 30 秒…</span>}
            </div>
          </div>

          {feedback && (
            <div className={`panel feedback-panel ${feedback.valid ? (feedback.isOptimal ? 'is-optimal' : 'is-valid') : 'is-invalid'}`}>
              <div className="feedback-head">
                <span className="eyebrow">判定</span>
                <h2>
                  {feedback.valid
                    ? (feedback.isOptimal
                      ? '最优拆法'
                      : ((feedback.gap ?? 0) > 0
                        ? `合法 · 综合分差 ${feedback.scoreGap ?? 0} · 还可少 ${feedback.gap} 手`
                        : `手数最优 · 综合分差 ${feedback.scoreGap ?? 0}`))
                    : '这份拆法还不成立'}
                </h2>
              </div>
              {feedback.valid ? (
                <>
                  <div className="feedback-meta">
                    你拆 <b>{feedback.hands}</b> 手 · 最少 <b>{feedback.minHands}</b> 手 · 价值差 <b>{(feedback.valueGap ?? 0) > 0 ? `+${feedback.valueGap}` : (feedback.valueGap ?? 0)}</b> · 综合分差 <b>{feedback.scoreGap ?? 0}</b> · 用时 <b>{(feedback.elapsedMs / 1000).toFixed(1)}</b> 秒
                    {feedback.autoSingles ? ` · 剩余 ${feedback.autoSingles} 张按单牌计` : ''}
                  </div>
                  <div className="feedback-breakdown">
                    {feedback.groupBaseValue !== undefined && <span className="weak-chip">组合基础 +{feedback.groupBaseValue}</span>}
                    {feedback.residueValue !== undefined && feedback.residueValue > 0 && <span className="weak-chip">单张碎片 −{feedback.residueValue}</span>}
                    <span className="weak-chip">回手分 {feedback.returnValue ?? 0}</span>
                    <span className="weak-chip">有回手启动 {feedback.startersWithReturn ?? 0}</span>
                    <span className="weak-chip">无回手启动 {feedback.startersWithoutReturn ?? 0}</span>
                  </div>
                  {feedback.myGroups && feedback.myGroups.length > 0 && (
                    <ValueBreakdown groups={feedback.myGroups} ctx={ctx} returnValue={feedback.returnValue ?? 0} />
                  )}
                  {feedback.truncated && <p className="warn-line">求解超时，最优解可能不完整。</p>}
                  <div className="compare-block">
                    <div className="compare-row">
                      <div className="compare-label">
                        <span className="eyebrow">我的拆法</span>
                        <span className="compare-meta">{feedback.hands} 手 · 价值 {feedback.myValue} · 综合分 {feedback.myScore}</span>
                      </div>
                      <div className="solution-row">
                        {(feedback.myGroups ?? []).map((grp, gi) => {
                          const rec = recognize(grp, ctx);
                          const best = rec.length ? rec.reduce((a, b) => (a.power >= b.power ? a : b)) : null;
                          const ev = feedback.comboEvals?.[gi];
                          return (
                            <div className="combo-unit" key={gi}>
                              <div className="combo-unit-head">
                                <span className="combo-unit-label">{best ? COMBO_LABEL[best.type] : '未成牌型'}</span>
                                {ev && (
                                  <span
                                    className={`combo-eval-badge ${ev.inOptimal ? 'ok' : 'warn'}`}
                                    title={ev.inOptimal ? '这一手出现在某条最优解中' : '这一手不在任何最优解中'}
                                  >
                                    {ev.inOptimal ? '最优解同款' : '可优化'}
                                  </span>
                                )}
                              </div>
                              <div className="combo-cards-stack">
                                {grp.map((c) => <MiniFace key={c.id} suit={c.suit} rank={c.rank} />)}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                    {(feedback.solutions ?? []).slice(0, 3).map((sol, si) => (
                      <div className="compare-row" key={si}>
                        <div className="compare-label">
                          <span className="eyebrow">综合分最优方案 {si + 1}</span>
                          <span className="compare-meta">{sol.length} 手 · 价值 {valueOfSolution(sol, ctx)} · 综合分 {valueOfSolution(sol, ctx) - EVAL_WEIGHTS.WH * sol.length}</span>
                        </div>
                        <div className="solution-row">
                          {sol.map((c, ci) => (
                            <div className="combo-unit" key={ci}>
                              <span className="combo-unit-label">{COMBO_LABEL[c.type]}</span>
                              <div className="combo-cards-stack">
                                {candidateToCards(c).map((f, fi) => <MiniFace key={fi} suit={f.suit} rank={f.rank} wild={f.wild} />)}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                    {(feedback.minHandsSolutions ?? []).slice(0, 2).map((sol, si) => (
                      <div className="compare-row" key={`min-${si}`}>
                        <div className="compare-label">
                          <span className="eyebrow">手数最少方案 {si + 1}</span>
                          <span className="compare-meta">{sol.length} 手 · 价值 {valueOfSolution(sol, ctx)} · 综合分 {valueOfSolution(sol, ctx) - EVAL_WEIGHTS.WH * sol.length}</span>
                        </div>
                        <div className="solution-row">
                          {sol.map((c, ci) => (
                            <div className="combo-unit" key={ci}>
                              <span className="combo-unit-label">{COMBO_LABEL[c.type]}</span>
                              <div className="combo-cards-stack">
                                {candidateToCards(c).map((f, fi) => <MiniFace key={fi} suit={f.suit} rank={f.rank} wild={f.wild} />)}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <>
                  <ul className="error-list">
                    {feedback.errors.slice(0, 6).map((e, i) => <li key={i}>{formatError(e, handById)}</li>)}
                  </ul>
                  <p className="feedback-note">修改分组后可以再次提交。</p>
                </>
              )}
              <div className="feedback-actions">
                <button type="button" className="btn btn-primary" onClick={() => startExercise()}>下一题</button>
              </div>
            </div>
          )}
        </section>

        <aside className="side-col">
          <div className="panel stats-panel">
            <div className="panel-head">
              <span className="eyebrow">训练复盘</span>
              <span className="eyebrow">SUMMARY</span>
            </div>
            <div className="stat-grid">
              <div className="stat"><span className="stat-label">累计提交</span><span className="stat-value">{summary.total}</span></div>
              <div className="stat"><span className="stat-label">最优率</span><span className="stat-value">{summary.valid ? `${summary.optimalRate}%` : '—'}</span></div>
              <div className="stat"><span className="stat-label">平均手数差</span><span className="stat-value">{summary.valid ? summary.avgGap.toFixed(1) : '—'}</span></div>
              <div className="stat"><span className="stat-label">平均用时</span><span className="stat-value">{summary.total ? `${(summary.avgTimeMs / 1000).toFixed(1)}s` : '—'}</span></div>
            </div>

            <div className="chart-block">
              <div className="spark-title">最近 8 局 · 差距曲线</div>
              <GapChart points={chartPoints} />
              <div className="chart-legend">
                <span><i className="legend-dot gap" />手数差</span>
                <span><i className="legend-dot val" />价值差</span>
              </div>
            </div>

            <div className={`eval-card ${verdict.tone}`}>
              <div className="eval-title">{verdict.title}</div>
              <p>{verdict.body}</p>
            </div>

            {summary.topErrors.length > 0 && (
              <div className="weak-block">
                <span className="weak-label">薄弱点</span>
                {summary.topErrors.map((e) => (
                  <span key={e.tag} className="weak-chip">{ERROR_LABEL[e.tag] ?? e.tag} ×{e.count}</span>
                ))}
              </div>
            )}

            {comboEvalStats.length > 0 && (
              <div className="combo-eval-block">
                <div className="spark-title">逐手评价 · 历史最优命中</div>
                {comboEvalStats.slice(0, 6).map((e) => {
                  const pct = Math.round((e.ok / e.total) * 100);
                  return (
                    <div className="combo-eval-row" key={e.type}>
                      <span className="combo-eval-type">{COMBO_LABEL[e.type as keyof typeof COMBO_LABEL] ?? e.type}</span>
                      <span className="combo-eval-bar"><i style={{ width: `${pct}%` }} /></span>
                      <span className="combo-eval-num">{pct}% · {e.ok}/{e.total}</span>
                    </div>
                  );
                })}
              </div>
            )}

            {summary.last.length > 0 && (
              <ul className="recent-list">
                {summary.last.slice(-5).reverse().map((a) => (
                  <li key={a.id}>
                    <span className="recent-time">{new Date(a.timestamp).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })}</span>
                    <span className={`recent-result ${a.isOptimal ? 'ok' : a.valid ? 'mid' : 'bad'}`}>{a.isOptimal ? '最优' : a.valid ? (a.gap > 0 ? `多 ${a.gap} 手` : '价值低') : '未通过'}</span>
                    <span className="recent-hands">{a.valid ? `${a.hands} 手` : '—'}</span>
                  </li>
                ))}
              </ul>
            )}

            <div className="stat-panel-links">
              <button type="button" className="link-btn" onClick={() => setView('overview')}>查看水平总览 →</button>
              <button type="button" className="link-btn" onClick={() => setView('guide')}>口算速查 →</button>
              {summary.total > 0 && (
                <button type="button" className="link-btn" onClick={handleClearHistory}>清空记录</button>
              )}
            </div>
          </div>
        </aside>
      </main>
      )}
    </div>
  );
}
