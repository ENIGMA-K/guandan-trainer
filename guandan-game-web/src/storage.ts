// localStorage 持久化：副历史（总览）/ 最近对局完整记录（复盘）/ 累计对局

import type { DealRecord, GameMode, Seat, TeamId } from '../../guandan-core/src/game/types';

export interface DealHistoryEntry {
  readonly at: number;
  readonly mode: GameMode;
  readonly dealNo: number;
  readonly level: number;
  readonly winnerTeam: TeamId;
  readonly delta: number;
  readonly overA: boolean;
  readonly levelsAfter: readonly [number, number];
  readonly order: readonly Seat[];
  readonly decisions: number;
  readonly matched: number;
}

export interface StoredGame {
  readonly id: string;
  readonly mode: GameMode;
  readonly startedAt: number;
  readonly endedAt: number | null;
  readonly winner: TeamId | null;
  readonly records: readonly DealRecord[];
}

export interface Store {
  readonly version: 1;
  readonly history: readonly DealHistoryEntry[];
  readonly games: readonly StoredGame[];
  readonly totals: { readonly fullGames: number; readonly fullWins: number };
}

const KEY = 'guandan-game-store-v1';

export function emptyStore(): Store {
  return { version: 1, history: [], games: [], totals: { fullGames: 0, fullWins: 0 } };
}

export function loadStore(): Store {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return emptyStore();
    const parsed = JSON.parse(raw) as Partial<Store> | null;
    if (!parsed || parsed.version !== 1) return emptyStore();
    return {
      version: 1,
      history: Array.isArray(parsed.history) ? parsed.history : [],
      games: Array.isArray(parsed.games) ? parsed.games : [],
      totals: {
        fullGames: Number(parsed.totals?.fullGames) || 0,
        fullWins: Number(parsed.totals?.fullWins) || 0,
      },
    };
  } catch {
    return emptyStore();
  }
}

export function saveStore(store: Store): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(store));
  } catch {
    /* storage unavailable — 保留内存态 */
  }
}

export function clearStore(): void {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
}
