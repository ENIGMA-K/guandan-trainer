// 展示文案 / 牌面工具（与 guandan-web 同款风格）

import type { Card, ComboType } from '../../guandan-core/src/types';
import type { Seat } from '../../guandan-core/src/game/types';
import { priorityOf } from '../../guandan-core/src/rule';

export const COMBO_LABEL: Record<ComboType, string> = {
  single: '单张',
  pair: '对子',
  triple: '三同张',
  'full-house': '三带对',
  straight: '顺子',
  'consecutive-pairs': '三连对',
  'steel-plate': '三同连张',
  bomb: '炸弹',
  'straight-flush': '同花顺',
  'joker-bomb': '四大天王',
};

const SUIT_SYMBOL: Record<string, string> = { spade: '♠', heart: '♥', club: '♣', diamond: '♦' };

export function suitSymbol(suit: string): string {
  return SUIT_SYMBOL[suit] ?? '★';
}

export function rankLabel(rank: number): string {
  if (rank === 15) return '小王';
  if (rank === 16) return '大王';
  if (rank === 11) return 'J';
  if (rank === 12) return 'Q';
  if (rank === 13) return 'K';
  if (rank === 14) return 'A';
  return String(rank);
}

export function isRedCard(card: Card): boolean {
  return card.suit === 'heart' || card.suit === 'diamond';
}

/** 级牌 / 级数标签（2..A） */
export function levelLabel(level: number): string {
  return rankLabel(level);
}

export const SEAT_NAME: Record<Seat, string> = { 0: '你', 1: '下家', 2: '搭档', 3: '上家' };
export const SEAT_POS: Record<Seat, string> = { 0: '南', 1: '东', 2: '北', 3: '西' };
export const TEAM_LABEL = ['我方', '对方'] as const;
export const RANK_NAME = ['头游', '二游', '三游', '末游'] as const;

export function seatLabel(seat: Seat): string {
  return SEAT_NAME[seat];
}

const SUIT_SORT: Record<string, number> = { spade: 0, heart: 1, club: 2, diamond: 3 };

/** 标准掼蛋手牌顺序：大王 > 小王 > 级牌 > A > K > ... > 2；同点按 ♠♥♣♦ */
export function sortForDisplay(cards: readonly Card[], level: number): Card[] {
  return cards.slice().sort((a, b) =>
    (priorityOf(b.rank, level) - priorityOf(a.rank, level)) ||
    ((SUIT_SORT[a.suit] ?? 9) - (SUIT_SORT[b.suit] ?? 9)) ||
    (a.deck - b.deck),
  );
}

export function cardShort(card: Card): string {
  if (card.suit === 'joker') return rankLabel(card.rank);
  return `${suitSymbol(card.suit)}${rankLabel(card.rank)}`;
}

export function cardsText(cards: readonly Card[], level: number): string {
  return sortForDisplay(cards, level).map(cardShort).join(' ');
}

/** 级牌选项 2..A */
export const LEVEL_OPTIONS: readonly number[] = Array.from({ length: 13 }, (_, i) => i + 2);

/** 页面侧边距可选值（px） */
export const SIDE_PAD_OPTIONS: readonly number[] = [12, 24, 32, 40, 48, 64];
