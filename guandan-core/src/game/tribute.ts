// 进贡 / 还贡 / 抗贡（官方竞赛规则 第十条）

import type { Card, RuleContext } from '../types';
import { priorityOf, isWildCard } from '../rule';
import { teamOf, type Seat, type TributeGift, type TributeReturn } from './types';

export interface TributePlan {
  readonly kind: 'single' | 'double' | 'anti';
  readonly gifts: readonly TributeGift[];
  readonly returnSteps: readonly { readonly from: Seat; readonly to: Seat }[];
  readonly leaderAfter: Seat;
}

function bigJokerCount(hand: readonly Card[]): number {
  return hand.filter((c) => c.suit === 'joker' && c.rank === 16).length;
}

/** 进贡牌：全手牌中牌点最大的一张，红心级牌除外 */
export function largestTributeCard(hand: readonly Card[], ctx: RuleContext): Card {
  const pool = hand.filter((c) => !isWildCard(c, ctx));
  if (pool.length === 0) throw new Error('没有可进贡的牌');
  let best = pool[0];
  for (const c of pool) {
    if (priorityOf(c.rank, ctx.level) > priorityOf(best.rank, ctx.level)) best = c;
  }
  return best;
}

/** 可还的牌：牌点 10（含）以下；若全手牌均大于 10，只能还最小的一张 */
export function allowedReturnCards(hand: readonly Card[], ctx: RuleContext): Card[] {
  const low = hand.filter((c) => c.suit !== 'joker' && c.rank <= 10);
  if (low.length > 0) return low;
  let best = hand[0];
  for (const c of hand) {
    if (priorityOf(c.rank, ctx.level) < priorityOf(best.rank, ctx.level)) best = c;
  }
  return [best];
}

/** 自动还贡：可还牌里最小的一张 */
export function autoReturnCard(hand: readonly Card[], ctx: RuleContext): Card {
  const allowed = allowedReturnCards(hand, ctx);
  let best = allowed[0];
  for (const c of allowed) {
    if (priorityOf(c.rank, ctx.level) < priorityOf(best.rank, ctx.level)) best = c;
  }
  return best;
}

/**
 * 根据上副游数顺序，计算本副进贡计划：
 * - 单贡：下游 → 上游（最大牌，红心级牌除外）；上游还贡；下游领出
 * - 双贡：双下两位都进贡，上游拿牌点大的、搭档拿小的；牌点相同按顺时针方向；
 *         还贡后由「进贡给上游者」领出
 * - 抗贡：下游（或双下方）抓到两个大王 → 不进贡，上游领出
 */
export function planTribute(
  order: readonly Seat[],
  hands: readonly (readonly Card[])[],
  ctx: RuleContext,
): TributePlan {
  const head = order[0];
  const partner = order[1];
  const isDouble = teamOf(order[0]) === teamOf(order[1]);

  if (!isDouble) {
    const tail = order[3];
    if (bigJokerCount(hands[tail]) >= 2) {
      return { kind: 'anti', gifts: [], returnSteps: [], leaderAfter: head };
    }
    const gift: TributeGift = { from: tail, to: head, card: largestTributeCard(hands[tail], ctx) };
    return {
      kind: 'single',
      gifts: [gift],
      returnSteps: [{ from: head, to: tail }],
      leaderAfter: tail,
    };
  }

  const l1 = order[2];
  const l2 = order[3];
  if (bigJokerCount(hands[l1]) + bigJokerCount(hands[l2]) >= 2) {
    return { kind: 'anti', gifts: [], returnSteps: [], leaderAfter: head };
  }

  const c1 = largestTributeCard(hands[l1], ctx);
  const c2 = largestTributeCard(hands[l2], ctx);
  const v1 = priorityOf(c1.rank, ctx.level);
  const v2 = priorityOf(c2.rank, ctx.level);

  let gifts: TributeGift[];
  if (v1 === v2) {
    // 牌点相同：按顺时针方向进贡（座位号 -1 方向）
    gifts = [
      { from: l1, to: ((l1 + 3) % 4) as Seat, card: c1 },
      { from: l2, to: ((l2 + 3) % 4) as Seat, card: c2 },
    ];
  } else {
    const bigGiver: Seat = v1 > v2 ? l1 : l2;
    const smallGiver: Seat = v1 > v2 ? l2 : l1;
    gifts = [
      { from: bigGiver, to: head, card: bigGiver === l1 ? c1 : c2 },
      { from: smallGiver, to: partner, card: smallGiver === l1 ? c1 : c2 },
    ];
  }

  const toHead = gifts.find((g) => g.to === head)!;
  const toPartner = gifts.find((g) => g.to === partner)!;
  return {
    kind: 'double',
    gifts,
    returnSteps: [
      { from: head, to: toHead.from },
      { from: partner, to: toPartner.from },
    ],
    leaderAfter: toHead.from,
  };
}

/** 把贡牌从进贡者手里移到收贡者手里（返回新 hands） */
export function applyGifts(
  hands: readonly (readonly Card[])[],
  gifts: readonly TributeGift[],
): Card[][] {
  const out = hands.map((h) => h.slice());
  for (const g of gifts) {
    const i = out[g.from].findIndex((c) => c.id === g.card.id);
    if (i >= 0) out[g.from].splice(i, 1);
    out[g.to].push(g.card);
  }
  return out;
}

/** 还贡：把牌从还贡者手里移到进贡者手里（返回新 hands） */
export function applyReturn(
  hands: readonly (readonly Card[])[],
  ret: TributeReturn,
): Card[][] {
  const out = hands.map((h) => h.slice());
  const i = out[ret.from].findIndex((c) => c.id === ret.card.id);
  if (i >= 0) out[ret.from].splice(i, 1);
  out[ret.to].push(ret.card);
  return out;
}
