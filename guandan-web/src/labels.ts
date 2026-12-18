import type { Card, ComboType, UsageCandidate } from '../../guandan-core/src/types';
import { SUIT_ORDER } from '../../guandan-core/src/types';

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

export interface FaceCard {
  readonly suit: string;
  readonly rank: number;
  readonly wild?: boolean;
}

/** UsageCandidate → 面牌列表（用于堆叠展示；wild 用占位面牌） */
export function candidateToCards(c: UsageCandidate): FaceCard[] {
  const out: FaceCard[] = [];
  for (let i = 0; i < 52; i++) {
    for (let k = 0; k < c.use[i]; k++) {
      out.push({ suit: SUIT_ORDER[Math.floor(i / 13)], rank: (i % 13) + 2 });
    }
  }
  for (let k = 0; k < c.use[52]; k++) out.push({ suit: 'joker', rank: 15 });
  for (let k = 0; k < c.use[53]; k++) out.push({ suit: 'joker', rank: 16 });
  for (let k = 0; k < c.wildUse; k++) out.push({ suit: 'wild', rank: 0, wild: true });
  return out;
}

export function candidateToText(c: UsageCandidate): string {
  const parts: string[] = [];
  for (let i = 0; i < 52; i++) {
    const n = c.use[i];
    if (n > 0) {
      const suit = SUIT_ORDER[Math.floor(i / 13)];
      const rank = (i % 13) + 2;
      parts.push(`${SUIT_SYMBOL[suit]}${rankLabel(rank)}${n > 1 ? `×${n}` : ''}`);
    }
  }
  if (c.use[52]) parts.push(`小王×${c.use[52]}`);
  if (c.use[53]) parts.push(`大王×${c.use[53]}`);
  if (c.wildUse) parts.push(`逢人配×${c.wildUse}`);
  return parts.join(' ');
}
