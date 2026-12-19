// 掼蛋全局训练 — 整局规则类型（座位 / 队伍 / 状态机数据结构）
// 规则来源：raw/rules/竞技掼蛋竞赛规则-试行-2022.md（第二条 升级/过A、第九条 借风、第十条 进贡还贡抗贡）

import type { Card, ComboDesc } from '../types';

/** 座位：0=你(南/下) → 1=下家(东/右) → 2=搭档(北/上) → 3=上家(西/左)，逆时针出牌 */
export type Seat = 0 | 1 | 2 | 3;
export type TeamId = 0 | 1;

export const SEATS: readonly Seat[] = [0, 1, 2, 3];

export function partnerOf(seat: Seat): Seat {
  return ((seat + 2) % 4) as Seat;
}

/** 0/2 一队（我方），1/3 一队（对方） */
export function teamOf(seat: Seat): TeamId {
  return (seat % 2) as TeamId;
}

export function nextSeat(seat: Seat): Seat {
  return ((seat + 1) % 4) as Seat;
}

export type DealAction =
  | { readonly kind: 'play'; readonly cards: readonly Card[] }
  | { readonly kind: 'pass' };

export interface LastPlay {
  readonly seat: Seat;
  readonly desc: ComboDesc;
  readonly cards: readonly Card[];
}

export interface PlayRecord {
  readonly seat: Seat;
  readonly kind: 'play' | 'pass';
  readonly cards?: readonly Card[];
  readonly combo?: ComboDesc;
  readonly trickNo: number;
}

export interface TributeGift {
  readonly from: Seat;
  readonly to: Seat;
  readonly card: Card;
}

export interface TributeReturn {
  readonly from: Seat;
  readonly to: Seat;
  readonly card: Card;
}

export interface TributeRecord {
  readonly kind: 'single' | 'double' | 'anti';
  readonly gifts: readonly TributeGift[];
  readonly returns: readonly TributeReturn[];
  readonly leaderAfter: Seat;
}

/** 还贡进行中的临时状态（phase === 'tribute' 时挂在 GameState 上） */
export interface TributeState {
  readonly record: TributeRecord;
  readonly pendingReturns: readonly { readonly from: Seat; readonly to: Seat }[];
  readonly hands: readonly (readonly Card[])[];
  readonly dealNo: number;
  readonly level: number;
  readonly levelOwner: TeamId;
}

/** 一副牌的全部进行中状态 */
export interface DealState {
  readonly dealNo: number;
  readonly level: number;              // 本副级牌 2..14（14 = A）
  readonly levelOwner: TeamId;         // 打级方（上副头游方）
  readonly openingHands: readonly (readonly Card[])[]; // 进贡完成后、出牌开始前的手牌（复盘用）
  readonly openingLeader: Seat;
  readonly hands: readonly (readonly Card[])[];        // 当前 4 家手牌
  readonly turn: Seat;
  readonly leader: Seat;               // 本圈领出者
  readonly lastPlay: LastPlay | null;  // 当前待压牌（null = 新一圈待领出）
  readonly passCount: number;          // 自 lastPlay 后连续过牌数
  readonly trickNo: number;
  readonly finished: readonly Seat[];  // 出完顺序（头游→）
  readonly ended: boolean;
  readonly records: readonly PlayRecord[];
  readonly tribute: TributeRecord | null; // 本副开局前的进贡（若有）
}

export interface DealResult {
  readonly order: readonly Seat[];     // [头游, 二游, 三游, 末游]
  readonly winnerTeam: TeamId;
  readonly delta: number;              // 升级数 1 / 2 / 3
  readonly overA: boolean;             // 是否过 A（整局结束）
  readonly levelsBefore: readonly [number, number];
  readonly levelsAfter: readonly [number, number];
  readonly nextLevel: number;          // 下一副级牌
  readonly nextLevelOwner: TeamId;
}

export interface ActionRecord {
  readonly seat: Seat;
  readonly kind: 'play' | 'pass';
  readonly cards?: readonly Card[];
}

/** 一副牌的完整记录（复盘 / 重放用） */
export interface DealRecord {
  readonly dealNo: number;
  readonly level: number;
  readonly levelOwner: TeamId;
  readonly hands: readonly (readonly Card[])[];  // 开局手牌（进贡后）
  readonly leader: Seat;
  readonly actions: readonly ActionRecord[];
  readonly tribute: TributeRecord | null;
  readonly result: DealResult;
}

export type GameMode = 'full' | 'single';
/** AI 策略：heuristic = 规则启发式（默认）；learned = 学习型（DanKS 式·轻量，见 aiLearned.ts） */
export type AiPolicy = 'heuristic' | 'learned';
export type GamePhase = 'tribute' | 'playing' | 'deal-end' | 'game-end';

export interface GameState {
  readonly mode: GameMode;
  readonly seed: number;
  readonly levels: readonly [number, number];
  readonly levelOwner: TeamId;
  readonly dealNo: number;
  readonly singleLevel: number | null;  // 单副模式指定的级牌
  readonly phase: GamePhase;
  readonly deal: DealState | null;
  readonly tribute: TributeState | null;
  readonly result: DealResult | null;   // 最近一副的结果（deal-end / game-end）
  readonly winner: TeamId | null;
  readonly records: readonly DealRecord[];
}
