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
import { beats, isBombType, isWildCard, priorityOf, rankStrengthOf, stateFromCards, stateKey } from '../rule';
import { solve } from '../solver';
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

export const K_CANDIDATES = 32;
export const STATE_DIM = 33;
export const ACTION_DIM = 28;
export const INPUT_DIM = STATE_DIM + ACTION_DIM; // 61（R4-S2 搭档/信念 +6 → 39/67 实测 −1.47pt 无增益，已回退）
export const HIDDEN_DIM = 128;
export const VALUE_HIDDEN = 32;
/** S4 精确手数：≤ EXACT_HANDS 张的手牌用 solve(minHands) 精解（否则贪心近似） */
export const EXACT_HANDS = 12;

/** 策略头（候选打分 MLP）权重 —— JSON 快照 / 互拍 / 联赛对手池只需要这些字段 */
export interface LearnedPolicy {
  readonly hidden: number;
  readonly inputDim: number;
  readonly stateDim: number;
  readonly w1: readonly number[];
  readonly b1: readonly number[];
  readonly w2: readonly number[];
  readonly b2: number;
}

/** 学习型 AI 完整权重（策略头 + 价值头 MLP；扁平数组，行主序 w1[hidden × inputDim]） */
export interface LearnedWeights extends LearnedPolicy {
  readonly valueHidden: number;
  readonly wv1: readonly number[]; // [valueHidden × stateDim]
  readonly bv1: readonly number[];
  readonly wv2: readonly number[]; // [valueHidden]
  readonly bv2: number;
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

// ── S4：精确手数 + R4-S1：拆牌价值（solve objective:'score' 一次双取）+ 模块级 memo ──
// ≤ EXACT_HANDS 张 → solve(…, {objective:'score', timeoutMs:3, k:0}) → minHands + bestScore（v3 分）
// 截断 / 失败回退：手数 → estimateHands 贪心、价值 → 0；>EXACT_HANDS：手数贪心、价值 0
const HAND_EVAL_MEMO_MAX = 200_000;
const handEvalMemo = new Map<string, HandEval>();

export interface HandEval {
  readonly hands: number;
  readonly value: number;
}

/** R4-S1：拆牌价值（v3 score = max Σ(candidateValue − WH)）归一化尺度 */
export const VALUE_SCALE = 200;

export function handEvalOf(hand: readonly Card[], ctx: RuleContext): HandEval {
  if (hand.length === 0) return { hands: 0, value: 0 };
  if (hand.length > EXACT_HANDS) return { hands: estimateHands(hand, ctx), value: 0 };
  const key = `${ctx.level}|${stateKey(stateFromCards(hand, ctx))}`;
  const cached = handEvalMemo.get(key);
  if (cached !== undefined) return cached;
  let out: HandEval;
  try {
    const r = solve(hand, ctx, { objective: 'score', timeoutMs: 3, k: 0 });
    out = r.truncated
      ? { hands: estimateHands(hand, ctx), value: 0 }
      : { hands: r.minHands, value: r.bestScore ?? 0 };
  } catch {
    out = { hands: estimateHands(hand, ctx), value: 0 };
  }
  if (handEvalMemo.size >= HAND_EVAL_MEMO_MAX) handEvalMemo.clear();
  handEvalMemo.set(key, out);
  return out;
}

/** 精确手数（S4；内部走 handEvalOf 的双取缓存） */
export function handCountOf(hand: readonly Card[], ctx: RuleContext): number {
  return handEvalOf(hand, ctx).hands;
}

/** 手牌最高单牌 priority（空手 0） */
function highestPriority(hand: readonly Card[], ctx: RuleContext): number {
  let hi = 0;
  for (const c of hand) {
    const pr = priorityOf(c.rank, ctx.level);
    if (pr > hi) hi = pr;
  }
  return hi;
}

/** 状态特征 32 维（只用 AiView + 级牌；含 S3 手数、S4 记牌 / 精确手数 · 控制牌 · 终局信号、S5 公开历史派生） */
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

  // S4：控制牌 + 终局信号（20–25）
  let jokers = 0;
  let levelCards = 0;
  let highest = 0;
  for (const c of view.hand) {
    if (c.suit === 'joker') jokers += 1;
    if (c.rank === ctx.level) levelCards += 1; // 级牌（含红桃级牌=逢人配）
    const pr = priorityOf(c.rank, ctx.level);
    if (pr > highest) highest = pr;
  }
  const oppA = counts[(seat + 1) % 4];
  const oppC = counts[(seat + 3) % 4];
  const oppMin = Math.min(oppA, oppC);

  // S5：公开历史（history）派生（26–31）
  const hist = view.history;
  let trailingPasses = 0;
  for (let i = hist.length - 1; i >= 0; i--) {
    if (hist[i].kind === 'pass') trailingPasses += 1;
    else break;
  }
  let oppBombs = 0;
  let partnerBombs = 0;
  let oppActs = 0;
  let oppPasses = 0;
  let partnerActs = 0;
  let partnerPasses = 0;
  for (const a of hist) {
    if (a.seat === seat) continue;
    if (a.seat === partnerSeat) {
      partnerActs += 1;
      if (a.kind === 'pass') partnerPasses += 1;
      else if (a.desc && isBombType(a.desc.type)) partnerBombs += 1;
    } else {
      oppActs += 1;
      if (a.kind === 'pass') oppPasses += 1;
      else if (a.desc && isBombType(a.desc.type)) oppBombs += 1;
    }
  }
  let oppBombLast3 = 0;
  for (let i = Math.max(0, hist.length - 3); i < hist.length; i++) {
    const a = hist[i];
    if (a.seat !== seat && a.seat !== partnerSeat && a.kind === 'play' && a.desc && isBombType(a.desc.type)) {
      oppBombLast3 = 1;
    }
  }

  // R4-S1：拆牌价值（≤12 张 solve objective:'score'，否则 0）
  const selfEval = handEvalOf(view.hand, ctx);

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
    selfEval.hands / 15, // S4：精确手数（≤12 张 solve，否则贪心）
    view.played.length / 108, // S4：记牌 —— 已出牌比例
    Math.max(0, unseenBig) / 27, // 未见的大牌（A / 级牌 / 王）
    Math.max(0, unseenJokers) / 2, // 未见王数
    bombThreat / 8, // 未见数 ≥4 的牌点数（对手可能成炸弹）
    jokers / 4, // S4：自己手牌王数
    levelCards / 8, // S4：级牌数（含逢人配）
    highest / 17, // S4：最高单牌 priority
    oppMin / 27, // S4：对手最少余牌
    oppA === 1 || oppC === 1 ? 1 : 0, // S4：任一对手剩 1 张
    counts[partnerSeat] <= 2 ? 1 : 0, // S4：搭档 ≤2 张
    trailingPasses / 3, // S5：当前一圈连续过牌
    oppBombs / 6, // S5：对手已出炸弹数
    partnerBombs / 3, // S5：搭档已出炸弹数
    oppActs > 0 ? oppPasses / oppActs : 0, // S5：对手过牌占比
    partnerActs > 0 ? partnerPasses / partnerActs : 0, // S5：搭档过牌占比
    oppBombLast3, // S5：最近 3 手内对手出炸弹
    selfEval.value / VALUE_SCALE, // R4-S1：拆牌价值 v3（≤12 张 solve score，否则 0）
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

/**
 * S6：候选集多样化 —— sorted 已按代价升序。
 * 第一遍：每种牌型取最便宜的一个（首次出现的该 type）；第二遍：按代价顺序补满到 K。
 */
function diversify(sorted: readonly PlayOption[], k: number): PlayOption[] {
  const picked = new Set<number>();
  const seen = new Set<ComboType>();
  for (let i = 0; i < sorted.length && picked.size < k; i++) {
    const t = sorted[i].desc.type;
    if (!seen.has(t)) {
      seen.add(t);
      picked.add(i);
    }
  }
  for (let i = 0; i < sorted.length && picked.size < k; i++) picked.add(i);
  return [...picked].sort((a, b) => a - b).map((i) => sorted[i]);
}

function passCandidate(
  view: AiView,
  stats: HandStats,
  handsBefore: number,
  ctx: RuleContext,
  valueBefore: number,
): LearnedCandidate {
  const f = new Array<number>(ACTION_DIM).fill(0);
  f[10] = 1; // isPass
  f[16] = view.hand.length / 27; // handAfter（不变）
  f[18] = Math.min(stats.bombs, 3) / 3;
  f[19] = stats.wilds / 2;
  f[21] = handsBefore / 15; // handsAfter（不变）
  f[22] = 0; // dHands
  f[25] = highestPriority(view.hand, ctx) / 17; // S4：出后（不变）剩余最高牌
  f[26] = valueBefore / VALUE_SCALE; // R4-S1：拆牌价值（过牌后不变）
  f[27] = 0; // R4-S1：valueDelta
  return { pass: true, option: null, feat: f }; // f[23]/f[24] (记牌候选特征) 保持 0
}

function optionCandidate(
  view: AiView,
  o: PlayOption,
  bombRanks: ReadonlySet<number>,
  costNorm: number,
  ctx: RuleContext,
  handsBefore: number,
  valueBefore: number,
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
  let valueAfter = 0;
  let rest: readonly Card[] = [];
  if (left > 0) {
    const ids = new Set(o.cards.map((c) => c.id));
    rest = hand.filter((c) => !ids.has(c.id));
    const rs = handStats(rest, ctx);
    f[18] = Math.min(rs.bombs, 3) / 3;
    f[19] = rs.wilds / 2;
    const re = handEvalOf(rest, ctx); // S4 手数 + R4-S1 拆牌价值（≤12 张）
    handsAfter = re.hands;
    valueAfter = re.value;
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
  f[25] = highestPriority(rest, ctx) / 17; // S4：出后剩余最高牌（出完 → 0）
  f[26] = valueAfter / VALUE_SCALE; // R4-S1：出后剩余手牌拆牌价值
  f[27] = (valueAfter - valueBefore) / VALUE_SCALE; // R4-S1：价值变化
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
  const evalBefore = handEvalOf(hand, ctx);
  const handsBefore = evalBefore.hands;
  const valueBefore = evalBefore.value;
  if (hand.length === 0) return [passCandidate(view, stats, 0, ctx, 0)];
  const bombRanks = naturalBombRanks(hand, ctx);
  const options = enumeratePlays(hand, ctx);
  const unseen = unseenByRank(view); // S4 记牌

  if (!view.lastPlay) {
    if (options.length === 0) return [passCandidate(view, stats, handsBefore, ctx, valueBefore)];
    const sorted = options
      .slice()
      .sort((a, b) => leadCost(a, ctx, bombRanks) - leadCost(b, ctx, bombRanks));
    const top = diversify(sorted, K_CANDIDATES);
    const norms = normalizeCosts(top.map((o) => leadCost(o, ctx, bombRanks)));
    return top.map((o, i) => optionCandidate(view, o, bombRanks, norms[i], ctx, handsBefore, valueBefore, unseen));
  }

  const target = view.lastPlay;
  const beating = options.filter((o) => beats(o.desc, target.desc, ctx));
  if (beating.length === 0) return [passCandidate(view, stats, handsBefore, ctx, valueBefore)];
  beating.sort((a, b) => beatCost(a, ctx, bombRanks) - beatCost(b, ctx, bombRanks));
  const top = diversify(beating, K_CANDIDATES);
  const norms = normalizeCosts(top.map((o) => beatCost(o, ctx, bombRanks)));
  return [
    passCandidate(view, stats, handsBefore, ctx, valueBefore),
    ...top.map((o, i) => optionCandidate(view, o, bombRanks, norms[i], ctx, handsBefore, valueBefore, unseen)),
  ];
}

/** 单个候选分数：输入 = 状态特征 ⊕ 候选特征（不额外分配数组） */
export function candidateScore(
  w: LearnedPolicy,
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

/** 价值头 V(s)：MLP stateDim → valueHidden(tanh) → 1 */
export function valueOf(w: LearnedWeights, state: readonly number[]): number {
  const V = w.valueHidden;
  const S = w.stateDim;
  let v = w.bv2;
  for (let j = 0; j < V; j++) {
    const row = j * S;
    let z = w.bv1[j];
    for (let i = 0; i < S; i++) z += w.wv1[row + i] * state[i];
    v += w.wv2[j] * Math.tanh(z);
  }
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
  w: LearnedPolicy = LEARNED_WEIGHTS,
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
