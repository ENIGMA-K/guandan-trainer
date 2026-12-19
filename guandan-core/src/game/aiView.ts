// AI 可观测信息集（AiView）——AI 决策函数只允许读这个掩码视图，不得接触 DealState 的隐藏信息
// 可观测 = 公开信息（待压牌 / 四家余牌数 / 已出完顺序 / 已打出的牌）+ 自己的手牌
// 不含：其他三家手牌、openingHands（起手牌）、records 本身（历史动作顺序）→ 不偷看
// S4 记牌：`played`（公开已出牌）显式加入 —— 见 wiki/synthesis/学习型AI-DanKS式-轻量.md「AI 可观测信息声明」

import type { Card } from '../types';
import type { DealState, LastPlay, Seat } from './types';

export interface AiView {
  readonly seat: Seat;
  readonly hand: readonly Card[];                                 // 自己的手牌（私有）
  readonly lastPlay: LastPlay | null;                             // 当前待压牌（公开）
  readonly handCounts: readonly [number, number, number, number]; // 四家余牌数（公开，报牌）
  readonly finished: readonly Seat[];                             // 已出完顺序（公开）
  readonly played: readonly Card[];                               // 已打出的牌（公开；不含仍在手牌中的贡/还贡牌）
}

/** 从完整 DealState 掩码出 seat 的 AI 可观测视图 */
export function aiViewOf(deal: DealState, seat: Seat): AiView {
  const h = deal.hands;
  const played: Card[] = [];
  for (const r of deal.records) {
    if (r.kind === 'play' && r.cards) {
      for (const c of r.cards) played.push(c);
    }
  }
  return {
    seat,
    hand: h[seat],
    lastPlay: deal.lastPlay,
    handCounts: [h[0].length, h[1].length, h[2].length, h[3].length],
    finished: deal.finished,
    played,
  };
}
