// 启发式 AI（3 家电脑玩家）+ 逐手建议（复盘用）
// 不使用 solver（27 张手牌 solve ~1.8s 太慢），用 enumeratePlays + 简单规则，零延迟。
// 只接受 AiView（可观测信息掩码）——不读其他家手牌 / 起手牌 / 历史动作。

import type { Card, RuleContext } from '../types';
import { beats, isBombType, rankStrengthOf, stateFromCards } from '../rule';
import { enumeratePlays, type PlayOption } from './plays';
import { partnerOf } from './types';
import type { AiView } from './aiView';

export type AiAction =
  | { readonly kind: 'play'; readonly cards: readonly Card[] }
  | { readonly kind: 'pass' };

function strengthOf(o: PlayOption, ctx: RuleContext): number {
  return rankStrengthOf(o.desc.type, o.desc.keyRank, ctx.level);
}

/** 手里自然同点 ≥4 张的牌点（拆了会拆炸弹） */
export function naturalBombRanks(hand: readonly Card[], ctx: RuleContext): ReadonlySet<number> {
  const st = stateFromCards(hand, ctx);
  const byRank = new Map<number, number>();
  for (let i = 0; i < 52; i++) {
    if (st.counts[i] > 0) {
      const rank = (i % 13) + 2;
      byRank.set(rank, (byRank.get(rank) ?? 0) + st.counts[i]);
    }
  }
  const out = new Set<number>();
  for (const [rank, n] of byRank) if (n >= 4) out.add(rank);
  return out;
}

export function usesRank(o: PlayOption, rank: number): number {
  let n = 0;
  for (let si = 0; si < 4; si++) n += o.use[si * 13 + (rank - 2)] ?? 0;
  return n;
}

export function breaksBomb(o: PlayOption, bombRanks: ReadonlySet<number>): boolean {
  if (o.desc.type === 'bomb' && bombRanks.has(o.desc.keyRank)) return false;
  for (const rank of bombRanks) if (usesRank(o, rank) > 0) return true;
  return false;
}

export function leadCost(o: PlayOption, ctx: RuleContext, bombRanks: ReadonlySet<number>): number {
  return (isBombType(o.desc.type) ? 10000 : 0)
    + (breaksBomb(o, bombRanks) ? 5000 : 0)
    + o.wildUse * 400
    + strengthOf(o, ctx) * 10
    - o.desc.size * 8;
}

export function beatCost(o: PlayOption, ctx: RuleContext, bombRanks: ReadonlySet<number>): number {
  return (isBombType(o.desc.type) ? 10000 : 0)
    + (breaksBomb(o, bombRanks) ? 5000 : 0)
    + o.wildUse * 400
    + strengthOf(o, ctx) * 10
    + o.desc.size;
}

const byCost = (ctx: RuleContext, bombRanks: ReadonlySet<number>) =>
  (a: PlayOption, b: PlayOption): number => beatCost(a, ctx, bombRanks) - beatCost(b, ctx, bombRanks);

/** 给 view.seat 的启发式建议（只读 AiView：自己手牌 / 待压牌 / 余牌数 / 已出完 + 级牌） */
export function suggestAction(view: AiView, ctx: RuleContext): AiAction {
  const hand = view.hand;
  if (hand.length === 0) return { kind: 'pass' };
  const options = enumeratePlays(hand, ctx);
  if (options.length === 0) return { kind: 'pass' };
  const bombRanks = naturalBombRanks(hand, ctx);
  const finishOpts = options.filter((o) => o.cards.length === hand.length);

  if (!view.lastPlay) {
    // ── 领出 ──
    if (finishOpts.length > 0) {
      finishOpts.sort((a, b) => leadCost(a, ctx, bombRanks) - leadCost(b, ctx, bombRanks));
      return { kind: 'play', cards: finishOpts[0].cards };
    }
    const sorted = options.slice().sort((a, b) => leadCost(a, ctx, bombRanks) - leadCost(b, ctx, bombRanks));
    return { kind: 'play', cards: sorted[0].cards };
  }

  const target = view.lastPlay;
  const beating = options.filter((o) => beats(o.desc, target.desc, ctx));
  if (beating.length === 0) return { kind: 'pass' };

  // 能一手出完 → 直接出
  const beatsFinish = finishOpts.filter((o) => beats(o.desc, target.desc, ctx));
  if (beatsFinish.length > 0) {
    beatsFinish.sort(byCost(ctx, bombRanks));
    return { kind: 'play', cards: beatsFinish[0].cards };
  }

  // 不压对家
  if (target.seat === partnerOf(view.seat)) return { kind: 'pass' };

  // 非炸弹的压法里优先不拆炸弹的
  const nonBomb = beating.filter((o) => !isBombType(o.desc.type));
  if (nonBomb.length > 0) {
    const clean = nonBomb.filter((o) => !breaksBomb(o, bombRanks));
    if (clean.length === 0) return { kind: 'pass' };
    clean.sort(byCost(ctx, bombRanks));
    return { kind: 'play', cards: clean[0].cards };
  }

  // 只剩炸弹：对手快出完 / 自己快出完时才炸
  const oppLeft = view.handCounts[target.seat];
  if (oppLeft <= 6 || hand.length <= 6) {
    beating.sort(byCost(ctx, bombRanks));
    return { kind: 'play', cards: beating[0].cards };
  }
  return { kind: 'pass' };
}
