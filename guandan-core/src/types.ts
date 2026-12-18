// 掼蛋拆牌训练器核心类型（实现 v0）
// 规则取值见 wiki/synthesis/规则表-官方竞赛规则-数据.md（status: pending-source）

export const SUIT_ORDER = ['spade', 'heart', 'club', 'diamond'] as const;
export type NonJokerSuit = (typeof SUIT_ORDER)[number];
export type Suit = NonJokerSuit | 'joker';

export type ComboType =
  | 'single' | 'pair' | 'triple' | 'full-house'
  | 'straight' | 'consecutive-pairs' | 'steel-plate'
  | 'bomb' | 'straight-flush' | 'joker-bomb';

/** rank: 2..14 = 2..A；15 = 小王；16 = 大王 */
export interface Card {
  readonly id: string;
  readonly deck: 0 | 1;
  readonly suit: Suit;
  readonly rank: number;
}

export interface RuleContext {
  readonly level: number;        // 2..14
  readonly variantId: string;    // 'official'
}

export interface WildAssignment {
  readonly cardId: string;
  readonly as: { readonly suit: NonJokerSuit; readonly rank: number };
}

export interface Combo {
  readonly type: ComboType;
  readonly cards: readonly Card[];
  readonly wildAssignments: readonly WildAssignment[];
  readonly power: number;
}

/** 求解器内部候选：用计数向量描述用牌（54 型：4 花色 × 13 点 + 2 王） */
export interface UsageCandidate {
  readonly type: ComboType;
  readonly use: readonly number[];   // length 54
  readonly wildUse: number;          // 逢人配用量
  readonly size: number;             // 总张数
  readonly keyRank: number;          // 比较用主牌点（牌面值编码）
  readonly wildRoles?: readonly { readonly rank: number; readonly suit?: NonJokerSuit }[];
}

/** 牌型描述子（beats / 比较用） */
export interface ComboDesc {
  readonly type: ComboType;
  readonly size: number;
  readonly keyRank: number;
}
