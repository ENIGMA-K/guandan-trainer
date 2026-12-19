// 出牌枚举：从手牌枚举全部合法牌型（复用 rule.ts 的 generateCandidates），并做压牌过滤

import type { Card, ComboDesc, RuleContext, UsageCandidate } from '../types';
import {
  TYPE_COUNT, generateCandidates, stateFromCards, firstNonZeroIdx, sumCounts,
  beats, comboPower, isWildCard,
} from '../rule';

const SUIT_INDEX: Record<string, number> = { spade: 0, heart: 1, club: 2, diamond: 3 };

export interface PlayOption {
  readonly cards: readonly Card[];
  readonly desc: ComboDesc;
  readonly power: number;
  readonly wildUse: number;
  readonly use: readonly number[];   // 54 型计数（用于「拆炸弹」判断）
}

/** 把一手牌映射到 54 型索引（逢人配单列） */
function buildIndexMaps(hand: readonly Card[], ctx: RuleContext): { byIndex: Card[][]; wilds: Card[] } {
  const byIndex: Card[][] = Array.from({ length: TYPE_COUNT }, () => []);
  const wilds: Card[] = [];
  for (const c of hand) {
    if (c.suit === 'joker') byIndex[c.rank === 15 ? 52 : 53].push(c);
    else if (isWildCard(c, ctx)) wilds.push(c);
    else byIndex[SUIT_INDEX[c.suit] * 13 + (c.rank - 2)].push(c);
  }
  return { byIndex, wilds };
}

function candidateCards(c: UsageCandidate, byIndex: Card[][], wilds: Card[]): Card[] | null {
  const out: Card[] = [];
  for (let i = 0; i < TYPE_COUNT; i++) {
    const n = c.use[i];
    if (n > 0) {
      if (byIndex[i].length < n) return null;
      for (let k = 0; k < n; k++) out.push(byIndex[i][k]);
    }
  }
  if (wilds.length < c.wildUse) return null;
  for (let k = 0; k < c.wildUse; k++) out.push(wilds[k]);
  return out;
}

/** 枚举手牌的全部合法出牌（每种牌型 + 具体牌张） */
export function enumeratePlays(hand: readonly Card[], ctx: RuleContext): PlayOption[] {
  const st = stateFromCards(hand, ctx);
  const { byIndex, wilds } = buildIndexMaps(hand, ctx);
  const out: PlayOption[] = [];
  const seen = new Set<string>();

  const add = (cand: UsageCandidate): void => {
    const cards = candidateCards(cand, byIndex, wilds);
    if (!cards || cards.length === 0) return;
    const idKey = cards.map((x) => x.id).sort().join(',');
    const key = `${cand.type}|${idKey}|${cand.keyRank}`;
    if (seen.has(key)) return;
    seen.add(key);
    out.push({
      cards,
      desc: { type: cand.type, size: cand.size, keyRank: cand.keyRank },
      power: comboPower(cand, ctx),
      wildUse: cand.wildUse,
      use: cand.use,
    });
  };

  for (let i = 0; i < TYPE_COUNT; i++) {
    if (st.counts[i] <= 0) continue;
    for (const c of generateCandidates(st, i, ctx)) add(c);
  }
  // 纯逢人配（手里只有红心级牌时）：单张按级牌算；两张可当对级牌
  if (st.wilds >= 1) {
    add({ type: 'single', use: new Array<number>(TYPE_COUNT).fill(0), wildUse: 1, size: 1, keyRank: ctx.level });
  }
  if (st.wilds >= 2) {
    add({ type: 'pair', use: new Array<number>(TYPE_COUNT).fill(0), wildUse: 2, size: 2, keyRank: ctx.level });
  }
  return out;
}

/**
 * 一组牌的全部合法牌型解释（按 (type, keyRank) 去重）：
 * 逢人配可以让同一组牌有多种解释（例：10 10 J J Q Q 可当三连对，也可当钢板），由出牌者选一种。
 */
export function identifyPlays(cards: readonly Card[], ctx: RuleContext): ComboDesc[] {
  if (cards.length === 0) return [];
  const st = stateFromCards(cards, ctx);
  if (sumCounts(st) === 0) {
    // 只有逢人配：单张按级牌算；两张可当对级牌
    if (st.wilds === 1) return [{ type: 'single', size: 1, keyRank: ctx.level }];
    if (st.wilds === 2) return [{ type: 'pair', size: 2, keyRank: ctx.level }];
    return [];
  }
  const pivot = firstNonZeroIdx(st);
  const out: ComboDesc[] = [];
  const seen = new Set<string>();
  // keepAllTypes=true：同一组牌多种解释（含同 (use,keyRank) 不同牌型，如 连对9 / 钢板9）都要列举
  for (const c of generateCandidates(st, pivot, ctx, true)) {
    if (c.wildUse !== st.wilds) continue;
    let eq = true;
    for (let i = 0; i < TYPE_COUNT; i++) {
      if (c.use[i] !== st.counts[i]) { eq = false; break; }
    }
    if (!eq) continue;
    const key = `${c.type}|${c.keyRank}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push({ type: c.type, size: cards.length, keyRank: c.keyRank });
  }
  return out;
}

/**
 * 选择这组牌的「出牌解释」：
 * - 有 target（跟牌）：在能压过 target 的解释里取 power 最高的一条；压不过返回 null
 * - 无 target（领出）：取 power 最高的解释
 */
export function choosePlayDesc(
  cards: readonly Card[],
  ctx: RuleContext,
  target?: ComboDesc | null,
): ComboDesc | null {
  const descs = identifyPlays(cards, ctx);
  if (descs.length === 0) return null;
  const cands = target ? descs.filter((d) => beats(d, target, ctx)) : descs;
  if (cands.length === 0) return null;
  let best = cands[0];
  let bestPower = comboPower(best, ctx);
  for (const d of cands.slice(1)) {
    const p = comboPower(d, ctx);
    if (p > bestPower) {
      best = d;
      bestPower = p;
    }
  }
  return best;
}

/** 识别一组牌的最佳牌型解释（领出语义：不看目标，取 power 最高者） */
export function identifyPlay(cards: readonly Card[], ctx: RuleContext): ComboDesc | null {
  return choosePlayDesc(cards, ctx, null);
}

/** 能压过 target 的选项 */
export function beatingPlays(options: readonly PlayOption[], target: ComboDesc, ctx: RuleContext): PlayOption[] {
  return options.filter((o) => beats(o.desc, target, ctx));
}
