// AI 可观测信息集（AiView）——AI 决策函数只允许读这个掩码视图，不得接触 DealState 的隐藏信息
// 可观测 = 公开信息（待压牌 / 四家余牌数 / 已出完顺序 / 已打出的牌 / 公开逐手动作）+ 自己的手牌
// 不含：其他三家手牌、openingHands（起手牌）→ 不偷看
// S4 记牌：`played`（公开已出牌）显式加入
// S5 公开历史：`history`（逐手 play/pass + 牌型 desc）显式加入 —— 见 wiki/synthesis/学习型AI-DanKS式-轻量.md「AI 可观测信息声明」

import type { Card, ComboDesc } from '../types';
import type { DealState, LastPlay, Seat } from './types';

/** S5：公开逐手动作（谁 / 出牌或过牌 / 出的牌 / 牌型；不含隐藏手牌） */
export interface PublicAction {
  readonly seat: Seat;
  readonly kind: 'play' | 'pass';
  readonly cards: readonly Card[];
  readonly desc: ComboDesc | null;
}

export interface AiView {
  readonly seat: Seat;
  readonly hand: readonly Card[];                                 // 自己的手牌（私有）
  readonly lastPlay: LastPlay | null;                             // 当前待压牌（公开）
  readonly handCounts: readonly [number, number, number, number]; // 四家余牌数（公开，报牌）
  readonly finished: readonly Seat[];                             // 已出完顺序（公开）
  readonly played: readonly Card[];                               // 已打出的牌（公开；不含仍在手牌中的贡/还贡牌）
  readonly history: readonly PublicAction[];                      // S5：公开逐手动作（时间序）
}

/** 从完整 DealState 掩码出 seat 的 AI 可观测视图 */
export function aiViewOf(deal: DealState, seat: Seat): AiView {
  const h = deal.hands;
  const played: Card[] = [];
  const history: PublicAction[] = [];
  for (const r of deal.records) {
    if (r.kind === 'play' && r.cards) {
      for (const c of r.cards) played.push(c);
      history.push({ seat: r.seat, kind: 'play', cards: r.cards, desc: r.combo ?? null });
    } else {
      history.push({ seat: r.seat, kind: 'pass', cards: [], desc: null });
    }
  }
  return {
    seat,
    hand: h[seat],
    lastPlay: deal.lastPlay,
    handCounts: [h[0].length, h[1].length, h[2].length, h[3].length],
    finished: deal.finished,
    played,
    history,
  };
}
