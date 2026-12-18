// 出牌流程：轮转 / 过牌 / 一圈结束 / 接风 / 游数 / 一副结束

import type { Card, RuleContext } from '../types';
import { beats } from '../rule';
import { choosePlayDesc, identifyPlays } from './plays';
import {
  partnerOf, teamOf,
  type DealAction, type DealState, type PlayRecord, type Seat,
} from './types';

/** 还有手牌的座位数 */
export function activeCount(hands: readonly (readonly Card[])[]): number {
  let n = 0;
  for (let s = 0; s < 4; s++) if (hands[s].length > 0) n++;
  return n;
}

/** 从 from 起按逆时针找下一个还有手牌的座位 */
export function nextActiveSeat(hands: readonly (readonly Card[])[], from: Seat): Seat {
  let s: Seat = from;
  for (let k = 0; k < 4; k++) {
    s = ((s + 1) % 4) as Seat;
    if (hands[s].length > 0) return s;
  }
  return from;
}

/** 校验当前行动座位（deal.turn）的这手操作是否合法；null = 合法，否则返回错误文案 */
export function validateDealAction(deal: DealState, action: DealAction, ctx: RuleContext): string | null {
  if (deal.ended) return '本副牌已结束';
  const seat = deal.turn;
  const hand = deal.hands[seat];

  if (action.kind === 'pass') {
    if (!deal.lastPlay) return '领出这一圈时不能过牌';
    return null;
  }

  if (action.cards.length === 0) return '请选择要出的牌';
  const handIds = new Set(hand.map((c) => c.id));
  const seen = new Set<string>();
  for (const c of action.cards) {
    if (!handIds.has(c.id)) return '所选的牌不在你的手牌中';
    if (seen.has(c.id)) return '同一张牌被重复选择';
    seen.add(c.id);
  }
  // 一组牌可能有多种解释（逢人配）：只要存在一种解释能压过上家即可
  const descs = identifyPlays(action.cards, ctx);
  if (descs.length === 0) return '这不是合法的牌型';
  if (deal.lastPlay && !descs.some((d) => beats(d, deal.lastPlay!.desc, ctx))) {
    const sameShape = descs.some(
      (d) => d.type === deal.lastPlay!.desc.type && d.size === deal.lastPlay!.desc.size,
    );
    return sameShape ? '牌点不够大，压不过上家的牌' : '牌型 / 张数不符，压不过上家的牌';
  }
  return null;
}

/** 执行一手操作（不校验，调用前先 validateDealAction） */
export function applyDealAction(deal: DealState, action: DealAction, ctx: RuleContext): DealState {
  const seat = deal.turn;
  const hand = deal.hands[seat];

  if (action.kind === 'pass') {
    if (!deal.lastPlay) throw new Error('领出时不能过牌');
    const records: PlayRecord[] = [...deal.records, { seat, kind: 'pass', trickNo: deal.trickNo }];
    const passes = deal.passCount + 1;

    const active = activeCount(deal.hands);
    const lastSeatActive = deal.hands[deal.lastPlay.seat].length > 0;
    const need = active - (lastSeatActive ? 1 : 0);

    if (passes >= need) {
      // 一圈结束：最后出牌者领出；若其已出完 → 搭档接风
      const last = deal.lastPlay;
      let nextLeader: Seat;
      if (deal.hands[last.seat].length > 0) {
        nextLeader = last.seat;
      } else {
        const p = partnerOf(last.seat);
        nextLeader = deal.hands[p].length > 0 ? p : nextActiveSeat(deal.hands, last.seat);
      }
      return {
        ...deal,
        turn: nextLeader,
        leader: nextLeader,
        lastPlay: null,
        passCount: 0,
        trickNo: deal.trickNo + 1,
        records,
      };
    }
    return { ...deal, turn: nextActiveSeat(deal.hands, seat), passCount: passes, records };
  }

  const desc = choosePlayDesc(action.cards, ctx, deal.lastPlay ? deal.lastPlay.desc : null);
  if (!desc) throw new Error(deal.lastPlay ? '压不过上家的牌' : '非法牌型');
  const playIds = new Set(action.cards.map((c) => c.id));
  const newHand = hand.filter((c) => !playIds.has(c.id));
  const hands = deal.hands.map((h, i) => (i === seat ? newHand : h));
  const finished = newHand.length === 0 ? [...deal.finished, seat] : deal.finished;
  const records: PlayRecord[] = [
    ...deal.records,
    { seat, kind: 'play', cards: action.cards, combo: desc, trickNo: deal.trickNo },
  ];

  // 三名运动员出完 → 一副结束；同队拿到头游+二游（双下）→ 提前结束
  const ended =
    finished.length >= 3 ||
    (finished.length === 2 && teamOf(finished[0]) === teamOf(finished[1]));

  const next: DealState = {
    ...deal,
    hands,
    records,
    finished,
    lastPlay: { seat, desc, cards: action.cards },
    passCount: 0,
    ended,
  };
  if (ended) return next;
  return { ...next, turn: nextActiveSeat(hands, seat) };
}
