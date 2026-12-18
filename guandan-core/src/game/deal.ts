// 发牌：2 副 108 张 → 4 家各 27 张（可复现，seed 注入）

import type { Card } from '../types';
import { SUIT_ORDER } from '../types';
import { mulberry32, shuffleSeeded, mixSeed } from './rng';

/** 生成某副牌用的 108 张整副牌；id 带 dealNo 前缀，跨副全局唯一 */
export function makeDeckForDeal(dealNo: number): Card[] {
  const cards: Card[] = [];
  const prefix = `d${dealNo}`;
  for (const deck of [0, 1] as const) {
    for (const suit of SUIT_ORDER) {
      for (let rank = 2; rank <= 14; rank++) {
        cards.push({ id: `${prefix}-${deck}-${suit}-${rank}`, deck, suit, rank });
      }
    }
    cards.push({ id: `${prefix}-${deck}-joker-15`, deck, suit: 'joker', rank: 15 });
    cards.push({ id: `${prefix}-${deck}-joker-16`, deck, suit: 'joker', rank: 16 });
  }
  return cards;
}

/** 可复现发牌：同一 (seed, dealNo) → 同一副手牌 */
export function dealHands(seed: number, dealNo: number): Card[][] {
  const rand = mulberry32(mixSeed(seed, dealNo));
  const deck = shuffleSeeded(makeDeckForDeal(dealNo), rand);
  const hands: Card[][] = [[], [], [], []];
  for (let i = 0; i < deck.length; i++) hands[i % 4].push(deck[i]);
  return hands;
}
