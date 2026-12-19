// 学习型 AI（DanKS 式·轻量）—— 候选条件化的 MLP 打分策略
//
// 骨架（同 DanKS 的「候选条件化」思路，轻量版）：
//   ① 候选检索：enumeratePlays → 按启发式代价（leadCost / beatCost）取 top-K；跟牌时并入「过牌」
//   ② 状态特征（20 维）：只从 AiView（可观测信息）+ 级牌抽（含手牌贪心手数 estimateHands、S4 记牌 unseen 统计）
//   ③ 候选特征（25 维）：牌型 one-hot / isPass / 张数 / 炸弹 / 逢人配 / 牌力 / 拆炸弹 /
//      出后手牌 / 一手出完 / 出后炸弹 / 出后逢人配 / 候选内启发式代价归一 /
//      出后手数（estimateHands）/ 手数变化 / 未见大于本候选的张数 / 是否当前最大
//   ④ 打分：MLP 45 → 64(tanh) → 1；softmax 得候选概率；推断取 argmax（确定性）
//   ⑤ 训练：自博弈 REINFORCE + 线性价值 baseline（aiLearnedTrain.ts / scripts/train-learned.ts）
// 权重：learnedWeights.ts（由 npm run ai:train 生成，勿手改）

import type { Card, ComboType, RuleContext } from '../types';
import { beats, isBombType, isWildCard, priorityOf, rankStrengthOf, stateFromCards } from '../rule';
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

export const K_CANDIDATES = 24;
export const STATE_DIM = 20;
export const ACTION_DIM = 25;
export const INPUT_DIM = STATE_DIM + ACTION_DIM; // 45
export const HIDDEN_DIM = 64;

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

/** S4 记牌：按 rank 统计「未见牌」（2..14 → index 0..12，小王 13，大王 14）= 全副 − 自己手牌 − 已出牌 */
function unseenByRank(view: AiView): number[] {
  const unseen = new Array<number>(15).fill(8); // 2..A 每牌点 8 张（两副 × 4 花色）
  unseen[13] = 2;
  unseen[14] = 2;
  for (const c of view.hand) unseen[c.rank - 2] -= 1;
  for (const c of view.played) unseen[c.rank - 2] -= 1;
  return unseen;
}

/** 状态特征 20 维（只用 AiView + 级牌；含 S3 手数、S4 记牌） */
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

  // S4 记牌派生量
  const unseen = unseenByRank(view);
  let unseenBig = 0;
  for (let i = 0; i < 15; i++) {
    if (priorityOf(i + 2, ctx.level) >= 14) unseenBig += unseen[i];
  }
  let bombThreat = 0;
  for (let i = 0; i < 13; i++) {
    if (unseen[i] >= 4) bombThreat += 1;
  }
  const unseenJokers = unseen[13] + unseen[14];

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
    estimateHands(view.hand, ctx) / 15, // S3：手牌贪心手数（residual hand 近似）
    view.played.length / 108, // S4：记牌 —— 已出牌比例
    Math.max(0, unseenBig) / 27, // 未见的大牌（A / 级牌 / 王）
    Math.max(0, unseenJokers) / 2, // 未见王数
    bombThreat / 8, // 未见数 ≥4 的牌点数（对手可能成炸弹）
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

function passCandidate(view: AiView, stats: HandStats, handsBefore: number): LearnedCandidate {
  const f = new Array<number>(ACTION_DIM).fill(0);
  f[10] = 1; // isPass
  f[16] = view.hand.length / 27; // handAfter（不变）
  f[18] = Math.min(stats.bombs, 3) / 3;
  f[19] = stats.wilds / 2;
  f[21] = handsBefore / 15; // handsAfter（不变）
  f[22] = 0; // dHands
  return { pass: true, option: null, feat: f }; // f[23]/f[24] (记牌候选特征) 保持 0
}

function optionCandidate(
  view: AiView,
  o: PlayOption,
  bombRanks: ReadonlySet<number>,
  costNorm: number,
  ctx: RuleContext,
  handsBefore: number,
  unseen: readonly number[],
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
  let handsAfter = 0;
  if (left > 0) {
    const ids = new Set(o.cards.map((c) => c.id));
    const rest = hand.filter((c) => !ids.has(c.id));
    const rs = handStats(rest, ctx);
    f[18] = Math.min(rs.bombs, 3) / 3;
    f[19] = rs.wilds / 2;
    handsAfter = estimateHands(rest, ctx); // S3：residual hand 近似手数
  }
  f[20] = costNorm;
  f[21] = handsAfter / 15;
  f[22] = (handsAfter - handsBefore) / 15;
  // S4 记牌：未见且比我这张大的牌数 / 是否「当前最大」
  const keyStr = rankStrengthOf(o.desc.type, o.desc.keyRank, ctx.level);
  let above = 0;
  for (let i = 0; i < 15; i++) {
    if (priorityOf(i + 2, ctx.level) > keyStr) above += unseen[i];
  }
  above = Math.max(0, above);
  f[23] = above / 27;
  f[24] = above === 0 ? 1 : 0;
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
  const handsBefore = hand.length > 0 ? estimateHands(hand, ctx) : 0;
  if (hand.length === 0) return [passCandidate(view, stats, 0)];
  const bombRanks = naturalBombRanks(hand, ctx);
  const options = enumeratePlays(hand, ctx);
  const unseen = unseenByRank(view); // S4 记牌

  if (!view.lastPlay) {
    if (options.length === 0) return [passCandidate(view, stats, handsBefore)];
    const sorted = options
      .slice()
      .sort((a, b) => leadCost(a, ctx, bombRanks) - leadCost(b, ctx, bombRanks));
    const top = sorted.slice(0, K_CANDIDATES);
    const norms = normalizeCosts(top.map((o) => leadCost(o, ctx, bombRanks)));
    return top.map((o, i) => optionCandidate(view, o, bombRanks, norms[i], ctx, handsBefore, unseen));
  }

  const target = view.lastPlay;
  const beating = options.filter((o) => beats(o.desc, target.desc, ctx));
  if (beating.length === 0) return [passCandidate(view, stats, handsBefore)];
  beating.sort((a, b) => beatCost(a, ctx, bombRanks) - beatCost(b, ctx, bombRanks));
  const top = beating.slice(0, K_CANDIDATES);
  const norms = normalizeCosts(top.map((o) => beatCost(o, ctx, bombRanks)));
  return [
    passCandidate(view, stats, handsBefore),
    ...top.map((o, i) => optionCandidate(view, o, bombRanks, norms[i], ctx, handsBefore, unseen)),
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

/**
 * 学习型 AI 的一步决策：候选集上 argmax（确定性）。只读 AiView + 级牌。
 * 注：S7 残局搜索 `endgameChoose`（aiEndgame.ts）已实现并测试，但实测无增益
 * （全量覆盖 74.38% 明显变差；仅领出 80.75% ≈ 与不接入持平）→ 默认不接入。
 */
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

// ── residual hand 近似（S3）：贪心拆牌 → 手数估计 ──────────
// 注：仅为特征用的近似（不保证最优）；顺序：同点炸弹 → 四王 → 顺子/连对/钢板 → 三张 → 对子 → 单张

// 索引 = rank − 2（2→0 … A(14)→12）；顺子含 A 低窗口 [A,2,3,4,5]
const STRAIGHT_WINDOWS: number[][] = [[12, 0, 1, 2, 3]];
for (let i = 0; i <= 8; i++) STRAIGHT_WINDOWS.push([i, i + 1, i + 2, i + 3, i + 4]);
const PAIR3_WINDOWS: number[][] = [[12, 0, 1]];
for (let i = 0; i <= 10; i++) PAIR3_WINDOWS.push([i, i + 1, i + 2]);
const PLATE_WINDOWS: number[][] = [];
for (let i = 0; i <= 11; i++) PLATE_WINDOWS.push([i, i + 1]);

/** 贪心拆牌近似：估算这手牌至少要几手（O(54)，专为特征用） */
export function estimateHands(hand: readonly Card[], ctx: RuleContext): number {
  if (hand.length === 0) return 0;
  const st = stateFromCards(hand, ctx);
  const cnt = new Array<number>(13).fill(0);
  for (let i = 0; i < 52; i++) cnt[i % 13] += st.counts[i];
  let jSmall = st.counts[52];
  let jBig = st.counts[53];
  let hands = 0;

  for (let i = 0; i < 13; i++) {
    if (cnt[i] >= 4) {
      hands += 1;
      cnt[i] = 0;
    }
  }
  if (jSmall >= 2 && jBig >= 2) {
    hands += 1;
    jSmall -= 2;
    jBig -= 2;
  }

  const takeWindows = (wins: readonly (readonly number[])[], per: number): void => {
    let progressed = true;
    while (progressed) {
      progressed = false;
      for (const w of wins) {
        let ok = true;
        for (const i of w) {
          if (cnt[i] < per) {
            ok = false;
            break;
          }
        }
        if (!ok) continue;
        for (const i of w) cnt[i] -= per;
        hands += 1;
        progressed = true;
      }
    }
  };
  takeWindows(STRAIGHT_WINDOWS, 1);
  takeWindows(PAIR3_WINDOWS, 2);
  takeWindows(PLATE_WINDOWS, 3);

  let triples = 0;
  let pairs = 0;
  let singles = 0;
  for (let i = 0; i < 13; i++) {
    triples += Math.floor(cnt[i] / 3);
    cnt[i] %= 3;
    pairs += Math.floor(cnt[i] / 2);
    cnt[i] %= 2;
    singles += cnt[i];
  }
  hands += triples + pairs + singles + jSmall + jBig;
  hands -= Math.min(triples, pairs); // 三带二：三张可带一对（仍 1 手）
  hands += st.wilds; // 逢人配兜底（每张按 1 手，保守）
  return hands;
}
