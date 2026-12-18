import type { Card, RuleContext, UsageCandidate } from './types';
import {
  TYPE_ORDER, stateFromCards, stateKey, subtractState,
  generateCandidates, firstNonZeroIdx, totalCards, sumCounts, emptyUse,
  priorityOf, bombPowerOf, isBombType, recognize, rankStrengthOf,
  type HandState,
} from './rule';
import { EVAL_WEIGHTS, GROUP_BASE, singleDebt } from './evaluate';

export interface SolveOptions {
  readonly k?: number;
  readonly timeoutMs?: number;
  readonly secondary?: 'none' | 'keep-bombs' | 'control-cards' | 'value';
  /** 'hands'（默认）= 手数优先；'score' = 综合分最优（value − WH·hands，可权衡） */
  readonly objective?: 'hands' | 'score';
}

export interface SolveResult {
  readonly minHands: number;
  readonly solutions: readonly (readonly UsageCandidate[])[];
  readonly truncated: boolean;
  readonly secondaryValue: number;
  readonly bestScore?: number;
  readonly stats: { readonly nodes: number; readonly memoHits: number; readonly elapsedMs: number };
}

const INF = 99;

export function candidateBombValue(c: UsageCandidate): number {
  if (!isBombType(c.type)) return 0;
  return bombPowerOf({ type: c.type, size: c.size, keyRank: c.keyRank });
}

export function candidateControlCount(c: UsageCandidate, ctx: RuleContext): number {
  if (c.type !== 'single' && c.type !== 'pair' && c.type !== 'triple') return 0;
  const threshold = priorityOf(14, ctx.level);
  let n = 0;
  if (priorityOf(c.keyRank, ctx.level) >= threshold) n += c.size - c.wildUse;
  n += c.wildUse; // 逢人配自身是级牌（priority 15 >= threshold）
  return n;
}

export function candidateRankValue(c: UsageCandidate, ctx: RuleContext): number {
  return rankStrengthOf(c.type, c.keyRank, ctx.level);
}

/** 组合层级基础值（v3） */
export function candidateGroupBase(c: UsageCandidate): number {
  return GROUP_BASE[c.type] ?? 0;
}

/** 单张碎片负债（v3） */
export function candidateResidue(c: UsageCandidate, ctx: RuleContext): number {
  if (c.type !== 'single') return 0;
  return singleDebt(priorityOf(c.keyRank, ctx.level));
}

export function candidateValue(c: UsageCandidate, ctx: RuleContext): number {
  return EVAL_WEIGHTS.WC * candidateControlCount(c, ctx)
    + EVAL_WEIGHTS.WB * candidateBombValue(c)
    + EVAL_WEIGHTS.WR * candidateRankValue(c, ctx)
    + EVAL_WEIGHTS.WG * candidateGroupBase(c)
    - EVAL_WEIGHTS.WS * candidateResidue(c, ctx);
}

function sortCands(cands: UsageCandidate[]): UsageCandidate[] {
  return cands.sort(
    (a, b) =>
      (b.size - a.size) ||
      ((TYPE_ORDER[b.type] ?? 0) - (TYPE_ORDER[a.type] ?? 0)) ||
      (b.keyRank - a.keyRank),
  );
}

/** 组合语义签名：忽略花色，只保留 牌型 + 牌点多重集 + 逢人配用量（同花顺因 type 不同仍区分） */
export function comboRankSignature(c: UsageCandidate): string {
  const ranks: number[] = [];
  for (let i = 0; i < 52; i++) {
    if (c.use[i] > 0) {
      const rank = (i % 13) + 2;
      for (let k = 0; k < c.use[i]; k++) ranks.push(rank);
    }
  }
  for (let k = 0; k < c.use[52]; k++) ranks.push(15);
  for (let k = 0; k < c.use[53]; k++) ranks.push(16);
  ranks.sort((a, b) => a - b);
  return `${c.type}|${c.keyRank}|${c.wildUse}|${ranks.join('.')}`;
}

/** 用真实 Card[] 计算同一套语义签名（用于把“我的每一手”与最优解的每一手对比） */
export function comboSignatureFromCards(cards: readonly Card[], ctx: RuleContext): string | null {
  const interps = recognize(cards, ctx);
  if (interps.length === 0) return null;
  const best = interps.reduce((a, b) => (a.power >= b.power ? a : b));
  const st = stateFromCards(cards, ctx);
  const ranks: number[] = [];
  for (let si = 0; si < 4; si++) {
    for (let r = 2; r <= 14; r++) {
      const n = st.counts[si * 13 + (r - 2)];
      for (let k = 0; k < n; k++) ranks.push(r);
    }
  }
  for (let k = 0; k < st.counts[52]; k++) ranks.push(15);
  for (let k = 0; k < st.counts[53]; k++) ranks.push(16);
  ranks.sort((a, b) => a - b);
  return `${best.type}|${best.keyRank}|${st.wilds}|${ranks.join('.')}`;
}

function solutionRankKey(path: readonly UsageCandidate[]): string {
  return path.map(comboRankSignature).sort().join(';');
}

export function solve(hand: readonly Card[], ctx: RuleContext, opts: SolveOptions = {}): SolveResult {
  const K = opts.k ?? 5;
  const timeoutMs = opts.timeoutMs ?? 3000;
  const started = Date.now();
  const deadline = started + timeoutMs;
  const start = stateFromCards(hand, ctx);
  const memo = new Map<string, number>();
  let nodes = 0;
  let memoHits = 0;
  let truncated = false;

  if (totalCards(start) === 0) {
    return { minHands: 0, solutions: [[]], truncated: false, secondaryValue: 0, stats: { nodes: 0, memoHits: 0, elapsedMs: 0 } };
  }

  function minHands(s: HandState): number {
    const total = totalCards(s);
    if (total === 0) return 0;
    if (sumCounts(s) === 0) return s.wilds; // 只剩逢人配 → 每张当单张
    const key = stateKey(s);
    const cached = memo.get(key);
    if (cached !== undefined) { memoHits++; return cached; }
    if (Date.now() > deadline) { truncated = true; return INF; }
    nodes++;
    const pivot = firstNonZeroIdx(s);
    const cands = sortCands(generateCandidates(s, pivot, ctx));
    let best = INF;
    for (const c of cands) {
      const v = 1 + minHands(subtractState(s, c));
      if (v < best) best = v;
    }
    memo.set(key, best);
    return best;
  }

  const minHandsValue = minHands(start);

  const objective = opts.objective ?? 'hands';

  if (objective === 'score') {
    // 综合分最优：Σ(value(c) − WH)，允许“多一手但保留炸弹/控制牌”
    const scoreMemo = new Map<string, number>();
    const wildSingleCandidate: UsageCandidate = { type: 'single', use: emptyUse(), wildUse: 1, size: 1, keyRank: ctx.level };
    const wildSingleScore = candidateValue(wildSingleCandidate, ctx) - EVAL_WEIGHTS.WH;

    function bestScoreOf(s: HandState): number {
      const total = totalCards(s);
      if (total === 0) return 0;
      if (sumCounts(s) === 0) return s.wilds * wildSingleScore;
      const key = stateKey(s);
      const cached = scoreMemo.get(key);
      if (cached !== undefined) { memoHits++; return cached; }
      if (Date.now() > deadline) { truncated = true; return -1e9; }
      nodes++;
      const pivot = firstNonZeroIdx(s);
      const cands = sortCands(generateCandidates(s, pivot, ctx));
      let best = -Infinity;
      for (const c of cands) {
        const step = candidateValue(c, ctx) - EVAL_WEIGHTS.WH;
        const v = step + bestScoreOf(subtractState(s, c));
        if (v > best) best = v;
      }
      scoreMemo.set(key, best);
      return best;
    }

    const bestScore = bestScoreOf(start);
    const scoreSolutions: UsageCandidate[][] = [];
    const seenScoreSol = new Set<string>();
    const scorePath: UsageCandidate[] = [];

    const recordScore = (): void => {
      const k = solutionRankKey(scorePath);
      if (seenScoreSol.has(k)) return;
      seenScoreSol.add(k);
      scoreSolutions.push(scorePath.slice());
    };

    function collectScore(s: HandState, target: number): void {
      if (scoreSolutions.length >= K) return;
      if (Date.now() > deadline) { truncated = true; return; }
      const total = totalCards(s);
      if (total === 0) { if (target === 0) recordScore(); return; }
      if (sumCounts(s) === 0) {
        if (target === s.wilds * wildSingleScore) {
          for (let i = 0; i < s.wilds; i++) scorePath.push(wildSingleCandidate);
          recordScore();
          for (let i = 0; i < s.wilds; i++) scorePath.pop();
        }
        return;
      }
      const key = stateKey(s);
      let m = scoreMemo.get(key);
      if (m === undefined) m = bestScoreOf(s);
      if (m !== target) return;
      const pivot = firstNonZeroIdx(s);
      const cands = sortCands(generateCandidates(s, pivot, ctx));
      for (const c of cands) {
        if (scoreSolutions.length >= K) return;
        const next = subtractState(s, c);
        const step = candidateValue(c, ctx) - EVAL_WEIGHTS.WH;
        const nk = stateKey(next);
        let rest = scoreMemo.get(nk);
        if (rest === undefined) rest = bestScoreOf(next);
        if (step + rest !== target) continue;
        scorePath.push(c);
        collectScore(next, target - step);
        scorePath.pop();
      }
    }

    collectScore(start, bestScore);

    return {
      minHands: minHandsValue,
      solutions: scoreSolutions,
      truncated,
      secondaryValue: 0,
      bestScore,
      stats: { nodes, memoHits, elapsedMs: Date.now() - started },
    };
  }

  // ── 次目标：字典序 (hands, -secondary) ──
  const secondary: 'none' | 'keep-bombs' | 'control-cards' | 'value' = opts.secondary ?? 'none';
  const metricOf = (c: UsageCandidate): number => {
    if (secondary === 'keep-bombs') return candidateBombValue(c);
    if (secondary === 'control-cards') return candidateControlCount(c, ctx);
    if (secondary === 'value') return candidateValue(c, ctx);
    return 0;
  };

  const minHandsOf = (s: HandState): number => {
    if (totalCards(s) === 0) return 0;
    if (sumCounts(s) === 0) return s.wilds;
    const k = stateKey(s);
    const v = memo.get(k);
    return v === undefined ? minHands(s) : v;
  };

  const bestSecondaryMemo = new Map<string, number>();
  function bestSecondary(s: HandState): number {
    const total = totalCards(s);
    if (total === 0) return 0;
    if (sumCounts(s) === 0) return secondary === 'control-cards' ? s.wilds : 0;
    const k = stateKey(s);
    const cached = bestSecondaryMemo.get(k);
    if (cached !== undefined) return cached;
    const target = minHandsOf(s);
    let best = -Infinity;
    const pivot = firstNonZeroIdx(s);
    for (const c of generateCandidates(s, pivot, ctx)) {
      const next = subtractState(s, c);
      if (1 + minHandsOf(next) !== target) continue;
      const v = metricOf(c) + bestSecondary(next);
      if (v > best) best = v;
    }
    if (best === -Infinity) best = 0;
    bestSecondaryMemo.set(k, best);
    return best;
  }

  const solutions: UsageCandidate[][] = [];
  const seenSol = new Set<string>();
  const path: UsageCandidate[] = [];

  function record(): void {
    const k = solutionRankKey(path);
    if (seenSol.has(k)) return;
    seenSol.add(k);
    solutions.push(path.slice());
  }

  function collect(s: HandState, remaining: number): void {
    if (solutions.length >= K) return;
    if (Date.now() > deadline) { truncated = true; return; }
    const total = totalCards(s);
    if (total === 0) { if (remaining === 0) record(); return; }
    if (sumCounts(s) === 0) {
      if (remaining === s.wilds) {
        for (let i = 0; i < s.wilds; i++) path.push({ type: 'single', use: emptyUse(), wildUse: 1, size: 1, keyRank: ctx.level });
        record();
        for (let i = 0; i < s.wilds; i++) path.pop();
      }
      return;
    }
    const key = stateKey(s);
    let m = memo.get(key);
    if (m === undefined) m = minHands(s);
    if (m !== remaining) return;
    const targetSec = secondary === 'none' ? 0 : bestSecondary(s);
    const pivot = firstNonZeroIdx(s);
    const cands = sortCands(generateCandidates(s, pivot, ctx));
    for (const c of cands) {
      if (solutions.length >= K) return;
      const next = subtractState(s, c);
      const nk = stateKey(next);
      let rest = memo.get(nk);
      if (rest === undefined) rest = minHands(next);
      if (1 + rest !== remaining) continue;
      if (secondary !== 'none' && metricOf(c) + bestSecondary(next) !== targetSec) continue;
      path.push(c);
      collect(next, remaining - 1);
      path.pop();
    }
  }

  collect(start, minHandsValue);

  return {
    minHands: minHandsValue,
    solutions,
    truncated,
    secondaryValue: secondary === 'none' ? 0 : bestSecondary(start),
    stats: { nodes, memoHits, elapsedMs: Date.now() - started },
  };
}

export function describeCandidate(c: UsageCandidate): string {
  return `${c.type}(${c.size})`;
}
