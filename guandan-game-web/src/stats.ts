// 总览统计：从 Store 派生聚合指标

import type { DealHistoryEntry, Store } from './storage';

export interface GameOverviewStats {
  readonly fullGames: number;
  readonly fullWins: number;
  readonly fullLosses: number;
  readonly singleDeals: number;
  readonly totalDeals: number;
  readonly decisions: number;
  readonly matched: number;
  readonly matchRate: number; // 0..100
  readonly levelCurve: Array<{ readonly mine: number; readonly theirs: number }>;
  readonly recentDeals: readonly DealHistoryEntry[];
}

export function buildGameStats(store: Store): GameOverviewStats {
  const history = store.history;
  const full = history.filter((h) => h.mode === 'full');
  const decisions = history.reduce((s, h) => s + h.decisions, 0);
  const matched = history.reduce((s, h) => s + h.matched, 0);
  return {
    fullGames: store.totals.fullGames,
    fullWins: store.totals.fullWins,
    fullLosses: Math.max(0, store.totals.fullGames - store.totals.fullWins),
    singleDeals: history.length - full.length,
    totalDeals: history.length,
    decisions,
    matched,
    matchRate: decisions > 0 ? Math.round((matched / decisions) * 100) : 0,
    levelCurve: full.slice(-14).map((h) => ({ mine: h.levelsAfter[0], theirs: h.levelsAfter[1] })),
    recentDeals: history.slice(-12).reverse(),
  };
}
