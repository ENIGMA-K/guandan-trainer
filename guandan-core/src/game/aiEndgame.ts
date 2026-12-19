// S7 残局搜索（残局手数精修）：hand ≤ ENDGAME_CARDS 时用拆牌求解器 solve(minHands) 做 1 步残局搜索
// 在 learned 分数前 ENDGAME_TOP 的候选里，取「出后剩余手牌 minHands 最小」者（平手取 learned 分数高）
// 仅用 AiView（自己手牌 + 级牌），不引入隐藏信息。

import type { Card, RuleContext } from '../types';
import { solve } from '../solver';
import type { LearnedCandidate } from './aiLearned';

export const ENDGAME_CARDS = 16;
export const ENDGAME_TOP = 8;
export const ENDGAME_TIMEOUT_MS = 30;

export function endgameChoose(
  hand: readonly Card[],
  cands: readonly LearnedCandidate[],
  scores: readonly number[],
  ctx: RuleContext,
): number {
  const order = scores
    .map((_, i) => i)
    .sort((a, b) => scores[b] - scores[a])
    .slice(0, ENDGAME_TOP);
  let bestIdx = order[0];
  let bestHands = Infinity;
  let bestScore = -Infinity;
  for (const i of order) {
    const c = cands[i];
    let rest: readonly Card[] = hand;
    if (!c.pass && c.option) {
      const ids = new Set(c.option.cards.map((x) => x.id));
      rest = hand.filter((x) => !ids.has(x.id));
    }
    const minHands = rest.length === 0
      ? 0
      : solve(rest, ctx, { timeoutMs: ENDGAME_TIMEOUT_MS }).minHands;
    const sc = scores[i];
    if (minHands < bestHands || (minHands === bestHands && sc > bestScore)) {
      bestHands = minHands;
      bestScore = sc;
      bestIdx = i;
    }
  }
  return bestIdx;
}
