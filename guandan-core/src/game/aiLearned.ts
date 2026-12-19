// 学习型 AI（DanKS 式·轻量）—— 候选条件化的 MLP 打分策略
//
// 骨架（同 DanKS 的「候选条件化」思路，轻量版）：
//   ① 候选检索：enumeratePlays → 按启发式代价（leadCost / beatCost）取 top-K；跟牌时并入「过牌」
//   ② 状态特征（15 维）：只从 AiView（可观测信息）+ 级牌抽
//   ③ 候选特征（21 维）：牌型 one-hot / isPass / 张数 / 炸弹 / 逢人配 / 牌力 / 拆炸弹 /
//      出后手牌 / 一手出完 / 出后炸弹 / 出后逢人配 / 候选内启发式代价归一
//   ④ 打分：MLP 36 → 32(tanh) → 1；softmax 得候选概率；推断取 argmax（确定性）
//   ⑤ 训练：自博弈 REINFORCE + 线性价值 baseline（aiLearnedTrain.ts / scripts/train-learned.ts）
// 权重：learnedWeights.ts（由 npm run ai:train 生成，勿手改）

import type { Card, ComboType, RuleContext } from '../types';
import { beats, isBombType, isWildCard, priorityOf, rankStrengthOf } from '../rule';
import { enumeratePlays, type PlayOption } from './plays';
import {
  beatCost, breaksBomb, leadCost, naturalBombRanks,
} from './ai';
import { partnerOf, teamOf } from './types';
import type { AiView } from './aiView';
import type { AiAction } from './ai';
import { LEARNED_WEIGHTS } from './learnedWeights';

export const COMBO_TYPES: readonly ComboType[] = [
  'single', 'pair', 'triple', 'full-house', 'straight',
  'consecutive-pairs', 'steel-plate', 'bomb', 'straight-flush', 'joker-bomb',
];

export const K_CANDIDATES = 16;
export const STATE_DIM = 15;
export const ACTION_DIM = 21;
export const INPUT_DIM = STATE_DIM + ACTION_DIM; // 36
export const HIDDEN_DIM = 32;

/** 学习型 AI 权重（扁平数组，行主序 w1[hidden × inputDim]） */
export interface LearnedWeights {
  readonly hidden: number;
  readonly inputDim: number;
  readonly stateDim: number;
  readonly w1: readonly number[];
  readonly b1: readonly number[];
  readonly w2: readonly number[];
  readonly b2: number;
  readonly wv: readonly number[]; // 线性价值头 V(s)（REINFORCE baseline）
  readonly bv: number;
}

export interface LearnedCandidate {
  readonly pass: boolean; // true = 过牌（option === null）
  readonly option: PlayOption | null;
  readonly feat: readonly number[];
}

interface HandStats {
  readonly wilds: number;
  readonly bombs: number;
  readonly high: number;
}

function handStats(hand: readonly Card[], ctx: RuleContext): HandStats {
  let wilds = 0;
  let high = 0;
  for (const c of hand) {
    if (isWildCard(c, ctx)) wilds += 1;
    if (priorityOf(c.rank, ctx.level) >= 14) high += 1;
  }
  return { wilds, bombs: naturalBombRanks(hand, ctx).size, high };
}

/** 状态特征 15 维（只用 AiView + 级牌） */
export function stateFeatures(view: AiView, ctx: RuleContext): number[] {
  const seat = view.seat;
  const counts = view.handCounts;
  const partnerSeat = partnerOf(seat);
  const stats = handStats(view.hand, ctx);
  const lp = view.lastPlay;

  let oppFinished = 0;
  for (const s of view.finished) {
    if (teamOf(s) !== teamOf(seat)) oppFinished += 1;
  }

  return [
    counts[seat] / 27,
    counts[(seat + 1) % 4] / 27,
    counts[(seat + 2) % 4] / 27,
    counts[(seat + 3) % 4] / 27,
    view.finished.length / 4,
    lp ? 0 : 1, // 领出
    lp && lp.seat === partnerSeat ? 1 : 0, // 待压牌来自对家
    lp && isBombType(lp.desc.type) ? 1 : 0,
    lp ? lp.desc.size / 10 : 0,
    lp ? rankStrengthOf(lp.desc.type, lp.desc.keyRank, ctx.level) / 17 : 0,
    view.finished.includes(partnerSeat) ? 1 : 0,
    oppFinished / 2,
    stats.wilds / 2,
    Math.min(stats.bombs, 3) / 3,
    stats.high / 27,
  ];
}

function normalizeCosts(costs: readonly number[]): number[] {
  let mn = Infinity;
  let mx = -Infinity;
  for (const v of costs) {
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  const span = mx - mn;
  return costs.map((v) => (span > 1e-9 ? (v - mn) / span : 0));
}

function passCandidate(view: AiView, stats: HandStats): LearnedCandidate {
  const f = new Array<number>(ACTION_DIM).fill(0);
  f[10] = 1; // isPass
  f[16] = view.hand.length / 27; // handAfter（不变）
  f[18] = Math.min(stats.bombs, 3) / 3;
  f[19] = stats.wilds / 2;
  return { pass: true, option: null, feat: f };
}

function optionCandidate(
  view: AiView,
  o: PlayOption,
  bombRanks: ReadonlySet<number>,
  costNorm: number,
  ctx: RuleContext,
): LearnedCandidate {
  const hand = view.hand;
  const f = new Array<number>(ACTION_DIM).fill(0);
  const t = COMBO_TYPES.indexOf(o.desc.type);
  if (t >= 0) f[t] = 1;
  f[11] = o.desc.size / 10;
  f[12] = isBombType(o.desc.type) ? 1 : 0;
  f[13] = o.wildUse / 2;
  f[14] = rankStrengthOf(o.desc.type, o.desc.keyRank, ctx.level) / 17;
  f[15] = breaksBomb(o, bombRanks) ? 1 : 0;
  const left = hand.length - o.cards.length;
  f[16] = left / 27;
  f[17] = left === 0 ? 1 : 0;
  if (left > 0) {
    const ids = new Set(o.cards.map((c) => c.id));
    const rest = hand.filter((c) => !ids.has(c.id));
    const rs = handStats(rest, ctx);
    f[18] = Math.min(rs.bombs, 3) / 3;
    f[19] = rs.wilds / 2;
  }
  f[20] = costNorm;
  return { pass: false, option: o, feat: f };
}

/**
 * 候选集（候选条件化）：
 * - 领出：enumeratePlays 按 leadCost 升序取 top-K
 * - 跟牌：能压的按 beatCost 升序取 top-K，并前置「过牌」；无可压 → 只返回过牌
 */
export function buildCandidates(view: AiView, ctx: RuleContext): LearnedCandidate[] {
  const hand = view.hand;
  const stats = handStats(hand, ctx);
  if (hand.length === 0) return [passCandidate(view, stats)];
  const bombRanks = naturalBombRanks(hand, ctx);
  const options = enumeratePlays(hand, ctx);

  if (!view.lastPlay) {
    if (options.length === 0) return [passCandidate(view, stats)];
    const sorted = options
      .slice()
      .sort((a, b) => leadCost(a, ctx, bombRanks) - leadCost(b, ctx, bombRanks));
    const top = sorted.slice(0, K_CANDIDATES);
    const norms = normalizeCosts(top.map((o) => leadCost(o, ctx, bombRanks)));
    return top.map((o, i) => optionCandidate(view, o, bombRanks, norms[i], ctx));
  }

  const target = view.lastPlay;
  const beating = options.filter((o) => beats(o.desc, target.desc, ctx));
  if (beating.length === 0) return [passCandidate(view, stats)];
  beating.sort((a, b) => beatCost(a, ctx, bombRanks) - beatCost(b, ctx, bombRanks));
  const top = beating.slice(0, K_CANDIDATES);
  const norms = normalizeCosts(top.map((o) => beatCost(o, ctx, bombRanks)));
  return [
    passCandidate(view, stats),
    ...top.map((o, i) => optionCandidate(view, o, bombRanks, norms[i], ctx)),
  ];
}

/** 单个候选分数：输入 = 状态特征 ⊕ 候选特征（不额外分配数组） */
export function candidateScore(
  w: LearnedWeights,
  state: readonly number[],
  cand: readonly number[],
): number {
  const H = w.hidden;
  const D = w.inputDim;
  const S = w.stateDim;
  let s = w.b2;
  for (let j = 0; j < H; j++) {
    const row = j * D;
    let z = w.b1[j];
    for (let i = 0; i < S; i++) z += w.w1[row + i] * state[i];
    for (let i = S; i < D; i++) z += w.w1[row + i] * cand[i - S];
    s += w.w2[j] * Math.tanh(z);
  }
  return s;
}

/** 线性价值头 V(s) */
export function valueOf(w: LearnedWeights, state: readonly number[]): number {
  let v = w.bv;
  for (let i = 0; i < w.stateDim; i++) v += w.wv[i] * state[i];
  return v;
}

export function softmax(scores: readonly number[]): number[] {
  const n = scores.length;
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (scores[i] > mx) mx = scores[i];
  const out = new Array<number>(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    out[i] = Math.exp(scores[i] - mx);
    sum += out[i];
  }
  for (let i = 0; i < n; i++) out[i] /= sum;
  return out;
}

function actionOfCandidate(c: LearnedCandidate): AiAction {
  if (c.pass || !c.option) return { kind: 'pass' };
  return { kind: 'play', cards: c.option.cards };
}

/** 学习型 AI 的一步决策：候选集上 argmax（确定性）。只读 AiView + 级牌。 */
export function learnedAction(
  view: AiView,
  ctx: RuleContext,
  w: LearnedWeights = LEARNED_WEIGHTS,
): AiAction {
  const cands = buildCandidates(view, ctx);
  if (cands.length === 1) return actionOfCandidate(cands[0]);
  const state = stateFeatures(view, ctx);
  let best = 0;
  let bestScore = -Infinity;
  for (let i = 0; i < cands.length; i++) {
    const s = candidateScore(w, state, cands[i].feat);
    if (s > bestScore) {
      bestScore = s;
      best = i;
    }
  }
  return actionOfCandidate(cands[best]);
}
