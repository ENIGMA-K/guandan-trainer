// localStorage 持久化：副历史（总览）/ 最近对局完整记录（复盘）/ 累计对局

import type { AiPolicy, DealRecord, GameMode, Seat, TeamId } from '../../guandan-core/src/game/types';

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

// ── 用户偏好（页面侧边距防刘海遮挡 · AI 强度） ────────────

export interface Prefs {
  readonly sidePad: number;   // px；0 = 默认（用 CSS 内置边距）
  readonly aiKind: AiPolicy;  // heuristic = 启发式（默认）；learned = 学习型（DanKS 式·轻量）
}

const PREF_KEY = 'guandan-game-prefs-v1';

function defaultPrefs(): Prefs {
  return { sidePad: 0, aiKind: 'heuristic' };
}

export function loadPrefs(): Prefs {
  try {
    const raw = localStorage.getItem(PREF_KEY);
    if (!raw) return defaultPrefs();
    const parsed = JSON.parse(raw) as Partial<Prefs> | null;
    const n = Number(parsed?.sidePad);
    const sidePad = Number.isFinite(n) && n >= 0 && n <= 200 ? n : 0;
    const aiKind: AiPolicy = parsed?.aiKind === 'learned' ? 'learned' : 'heuristic';
    return { sidePad, aiKind };
  } catch {
    return defaultPrefs();
  }
}

export function savePrefs(prefs: Prefs): void {
  try {
    localStorage.setItem(PREF_KEY, JSON.stringify(prefs));
  } catch {
    /* ignore */
  }
}
