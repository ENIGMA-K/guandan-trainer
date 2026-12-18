import type { Card, Suit } from './types';
import { SUIT_ORDER } from './types';

let autoId = 0;

/** 测试/CLI 用构造器：id 自动唯一 */
export function card(suit: Suit, rank: number, deck: 0 | 1 = 0): Card {
  return { id: `${deck}-${suit}-${rank}-${autoId++}`, deck, suit, rank };
}

export function makeDeck(): Card[] {
  const cards: Card[] = [];
  for (const deck of [0, 1] as const) {
    for (const suit of SUIT_ORDER) {
      for (let rank = 2; rank <= 14; rank++) cards.push(card(suit, rank, deck));
    }
    cards.push(card('joker', 15, deck)); // 小王
    cards.push(card('joker', 16, deck)); // 大王
  }
  return cards;
}

const RANK_TOKENS: Record<string, number> = { J: 11, Q: 12, K: 13, A: 14 };
const SUIT_TOKENS: Record<string, Suit> = { S: 'spade', H: 'heart', C: 'club', D: 'diamond' };

/**
 * 解析手牌字符串：
 *   "S3 H4 C5 D6 S7"  → 花色 S/H/C/D + 点数（2..10 J Q K A）
 *   "3 4 5 6 7"        → 无花色默认黑桃
 * 王：用 "小"/"大" 两个 token（小王/大王）
 */
export function parseHand(spec: string): Card[] {
  const tokens = spec.trim().split(/\s+/).filter(Boolean);
  return tokens.map((tok) => {
    if (tok === '小') return card('joker', 15);
    if (tok === '大') return card('joker', 16);
    let suit: Suit = 'spade';
    let rest = tok;
    const head = tok[0].toUpperCase();
    if (SUIT_TOKENS[head]) {
      suit = SUIT_TOKENS[head];
      rest = tok.slice(1);
    }
    const up = rest.toUpperCase();
    const rank = RANK_TOKENS[up] ?? Number.parseInt(up, 10);
    if (!Number.isInteger(rank) || rank < 2 || rank > 14) {
      throw new Error(`无法解析牌 token: ${tok}`);
    }
    return card(suit, rank);
  });
}
