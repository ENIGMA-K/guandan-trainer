import type { Card, RuleContext } from './types';
import { isWildCard, isBombType } from './rule';
import { solve } from './solver';

/** 校准 v0 权重：10·H* + 30·W + 6·O + 8·S + 12·B_h */
export function difficultyOf(hand: readonly Card[], ctx: RuleContext): number {
  const res = solve(hand, ctx, { k: 5 });
  const sol = res.solutions[0] ?? [];
  const W = hand.filter((c) => isWildCard(c, ctx)).length;
  const O = Math.min(res.solutions.length, 5);
  const S = sol.filter(
    (c) => c.type === 'straight' || c.type === 'consecutive-pairs' || c.type === 'steel-plate' || c.type === 'straight-flush',
  ).length;
  const Bh = sol.filter((c) => isBombType(c.type)).length;
  return 10 * res.minHands + 30 * W + 6 * O + 8 * S + 12 * Bh;
}

export function difficultyTier(d: number): 1 | 2 | 3 | 4 | 5 {
  if (d < 80) return 1;
  if (d < 120) return 2;
  if (d < 160) return 3;
  if (d < 200) return 4;
  return 5;
}
