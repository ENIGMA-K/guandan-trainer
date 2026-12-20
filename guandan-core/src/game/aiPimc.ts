// R4-S3：PIMC 残局搜索（隐藏牌确定化 + 启发式 rollout）
//
// 只读 AiView（公开信息）：未见牌池 = 108 张模板 − 自己手牌 − played（按 deck/suit/rank 多重集），
// 再按 handCounts 随机分给其他 3 家 → 合成 DealState → applyDealAction → suggestAction rollout。
// 触发：自己手牌 ≤ PIMC_MAX_HAND；只对 learned 分数 top PIMC_TOP 的候选做搜索；
// leaf：终局 = 本队头游 ? 1 : 0；未终局 = clamp((oppMin − teamMin)/8, −1, 1)（精确手数）。

import type { Card, RuleContext } from '../types';
import type { AiAction } from './ai';
import { suggestAction } from './ai';
import { aiViewOf, type AiView } from './aiView';
import { makeDeckForDeal } from './deal';
import { applyDealAction } from './flow';
import { mulberry32, mixSeed, shuffleSeeded } from './rng';
import { partnerOf, teamOf, type DealAction, type DealState, type Seat } from './types';
import {
  buildCandidates, candidateScore, handCountOf, stateFeatures,
  type LearnedCandidate, type LearnedPolicy,
} from './aiLearned';
import { LEARNED_WEIGHTS } from './learnedWeights';

export const PIMC_MAX_HAND = 8;
export const PIMC_SAMPLES = 8;
export const PIMC_TOP = 4;
export const PIMC_MARGIN = 0.08; // 挑战者须比 learned argmax 的 leaf 均值高 ≥ margin 才替换
export const PIMC_ROLLOUT_GUARD = 200;

export interface PimcOptions {
  readonly maxHand?: number;
  readonly samples?: number;
  readonly top?: number;
  readonly margin?: number;
}

function cardKey(c: Card): string {
  return `${c.deck}-${c.suit}-${c.rank}`;
}

/** 未见牌池：108 张模板 − 自己手牌 − 已出牌；长度与余牌数不符 → null（回退 argmax） */
export function unseenPoolOf(view: AiView): Card[] | null {
  const used = new Map<string, number>();
  for (const c of view.hand) used.set(cardKey(c), (used.get(cardKey(c)) ?? 0) + 1);
  for (const c of view.played) used.set(cardKey(c), (used.get(cardKey(c)) ?? 0) + 1);
  const pool: Card[] = [];
  for (const c of makeDeckForDeal(0)) {
    const k = cardKey(c);
    const n = used.get(k) ?? 0;
    if (n > 0) used.set(k, n - 1);
    else pool.push(c);
  }
  const expected = view.handCounts[0] + view.handCounts[1] + view.handCounts[2] + view.handCounts[3]
    - view.hand.length;
  return pool.length === expected ? pool : null;
}

/** 确定化：未见牌池洗牌后按 handCounts 分给其他 3 家（已出完 = 0 张） */
export function determinizeHands(view: AiView, rnd: () => number): Card[][] | null {
  const pool = unseenPoolOf(view);
  if (!pool) return null;
  const shuffled = shuffleSeeded(pool, rnd);
  const hands: Card[][] = [[], [], [], []];
  hands[view.seat] = view.hand.slice();
  let p = 0;
  for (let s = 0; s < 4; s++) {
    if (s === view.seat) continue;
    const n = view.handCounts[s];
    hands[s] = shuffled.slice(p, p + n);
    p += n;
  }
  return p === shuffled.length ? hands : null;
}

/** 合成 DealState（只填 applyDealAction / aiViewOf / suggestAction 需要的字段） */
function dealFromView(view: AiView, ctx: RuleContext, hands: readonly (readonly Card[])[]): DealState {
  let trailing = 0;
  for (let i = view.history.length - 1; i >= 0; i--) {
    if (view.history[i].kind === 'pass') trailing += 1;
    else break;
  }
  return {
    dealNo: 0,
    level: ctx.level,
    levelOwner: 0,
    openingHands: hands,
    openingLeader: view.seat,
    hands,
    turn: view.seat,
    leader: view.lastPlay ? view.lastPlay.seat : view.seat,
    lastPlay: view.lastPlay,
    passCount: view.lastPlay ? trailing : 0,
    trickNo: 0,
    finished: view.finished,
    ended: false,
    records: [],
    tribute: null,
  };
}

/** rollout 到本家下次行动或终局 → leaf ∈ [−1, 1] */
function rolloutLeaf(deal: DealState, ctx: RuleContext, mySeat: Seat): number {
  let s = deal;
  let guard = 0;
  while (!s.ended && s.turn !== mySeat && guard < PIMC_ROLLOUT_GUARD) {
    guard += 1;
    s = applyDealAction(s, suggestAction(aiViewOf(s, s.turn), ctx), ctx);
  }
  if (s.ended) return teamOf(s.finished[0]) === teamOf(mySeat) ? 1 : 0;
  const myH = handCountOf(s.hands[mySeat], ctx);
  const partnerH = handCountOf(s.hands[partnerOf(mySeat)], ctx);
  const o1 = handCountOf(s.hands[(mySeat + 1) % 4], ctx);
  const o3 = handCountOf(s.hands[(mySeat + 3) % 4], ctx);
  const teamMin = Math.min(myH, partnerH);
  const oppMin = Math.min(o1, o3);
  return Math.max(-1, Math.min(1, (oppMin - teamMin) / 8));
}

/** 局面指纹（同局面同 seed → 同选择） */
function viewSeed(view: AiView): number {
  let h = 2166136261 ^ view.seat;
  const mixStr = (s: string): void => {
    for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619) >>> 0;
  };
  for (const c of view.hand) mixStr(c.id);
  for (const c of view.played) mixStr(c.id);
  mixStr(`|${view.handCounts.join(',')}|${view.finished.join(',')}|${view.history.length}`);
  const lp = view.lastPlay;
  mixStr(lp ? `|lp:${lp.seat}:${lp.desc.type}:${lp.desc.keyRank}` : '|lead');
  return h >>> 0;
}

/**
 * PIMC 残局选择：返回 cands 下标。
 * 不触发（手牌 > maxHand / 候选 ≤1 / 确定化失败）→ 回退 learned argmax。
 */
export function pimcChoose(
  view: AiView,
  ctx: RuleContext,
  cands: readonly LearnedCandidate[],
  scores: readonly number[],
  opts: PimcOptions = {},
): number {
  let best = 0;
  for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
  if (cands.length <= 1) return best;
  if (view.hand.length > (opts.maxHand ?? PIMC_MAX_HAND)) return best;

  const samples = opts.samples ?? PIMC_SAMPLES;
  const topN = Math.max(1, Math.min(opts.top ?? PIMC_TOP, cands.length));
  const order = scores
    .map((_, i) => i)
    .sort((a, b) => scores[b] - scores[a])
    .slice(0, topN);

  const seed = viewSeed(view);
  const total = new Map<number, number>();
  let used = 0;
  for (let d = 0; d < samples; d++) {
    const rnd = mulberry32(mixSeed(seed, d + 1));
    const hands = determinizeHands(view, rnd);
    if (!hands) continue;
    const base = dealFromView(view, ctx, hands);
    used += 1;
    for (const idx of order) {
      const c = cands[idx];
      const action: DealAction = c.pass || !c.option
        ? { kind: 'pass' }
        : { kind: 'play', cards: c.option.cards };
      let leaf: number;
      try {
        leaf = rolloutLeaf(applyDealAction(base, action, ctx), ctx, view.seat);
      } catch {
        leaf = -1;
      }
      total.set(idx, (total.get(idx) ?? 0) + leaf);
    }
  }
  if (used === 0) return best;

  const avgOf = (idx: number): number => (total.get(idx) ?? 0) / used;
  let challenger = best;
  let cVal = -Infinity;
  for (const idx of order) {
    const v = avgOf(idx) + 1e-4 * scores[idx]; // learned 分数只作平手 tie-break
    if (v > cVal) {
      cVal = v;
      challenger = idx;
    }
  }
  if (challenger !== best) {
    const margin = opts.margin ?? PIMC_MARGIN;
    if (avgOf(challenger) - avgOf(best) < margin) return best; // 噪声内 → 保留 learned argmax
  }
  return challenger;
}

/** 学习型 + PIMC 残局搜索的一步决策（bench --pimc 用；同样只读 AiView + 级牌） */
export function learnedActionPimc(
  view: AiView,
  ctx: RuleContext,
  w: LearnedPolicy = LEARNED_WEIGHTS,
): AiAction {
  const cands = buildCandidates(view, ctx);
  if (cands.length === 1) {
    const c0 = cands[0];
    return c0.pass || !c0.option ? { kind: 'pass' } : { kind: 'play', cards: c0.option.cards };
  }
  const state = stateFeatures(view, ctx);
  const scores = cands.map((c) => candidateScore(w, state, c.feat));
  const c = cands[pimcChoose(view, ctx, cands, scores)];
  return c.pass || !c.option ? { kind: 'pass' } : { kind: 'play', cards: c.option.cards };
}
