import { describe, it, expect } from 'vitest';
import type { Card, RuleContext } from '../src/types';
import { parseHand } from '../src/cards';
import type { DealState, GameState, Seat, TeamId } from '../src/game/types';
import { enumeratePlays, identifyPlay, identifyPlays, choosePlayDesc, beatingPlays } from '../src/game/plays';
import { applyDealAction, validateDealAction } from '../src/game/flow';
import {
  largestTributeCard, allowedReturnCards, autoReturnCard, planTribute,
} from '../src/game/tribute';
import { computeDealResult } from '../src/game/level';
import {
  newGame, applyGameAction, startNextDeal, submitReturn, aiAct,
} from '../src/game/game';
import { suggestAction } from '../src/game/ai';
import { aiViewOf } from '../src/game/aiView';
import { dealHands } from '../src/game/deal';

const ctx = (level: number): RuleContext => ({ level, variantId: 'official' });

function cardAt(hand: readonly Card[], suit: string, rank: number): Card {
  const c = hand.find((x) => x.suit === suit && x.rank === rank);
  if (!c) throw new Error(`no card ${suit} ${rank}`);
  return c;
}

function mkDeal(opts: {
  hands: string[];
  level?: number;
  levelOwner?: TeamId;
  turn?: Seat;
  finished?: Seat[];
  ended?: boolean;
  lastPlay?: DealState['lastPlay'];
  passCount?: number;
  trickNo?: number;
}): DealState {
  const hands = opts.hands.map((h) => parseHand(h));
  const turn = opts.turn ?? 0;
  return {
    dealNo: 1,
    level: opts.level ?? 2,
    levelOwner: opts.levelOwner ?? 0,
    openingHands: hands,
    openingLeader: turn,
    hands,
    turn,
    leader: turn,
    lastPlay: opts.lastPlay ?? null,
    passCount: opts.passCount ?? 0,
    trickNo: opts.trickNo ?? 1,
    finished: opts.finished ?? [],
    ended: opts.ended ?? false,
    records: [],
    tribute: null,
  };
}

// ── 出牌枚举 ──────────────────────────────────────────────
describe('enumeratePlays / identifyPlay', () => {
  it('枚举对子与单张', () => {
    const opts = enumeratePlays(parseHand('S3 H3 S5'), ctx(2));
    const types = new Set(opts.map((o) => o.desc.type));
    expect(types.has('pair')).toBe(true);
    expect(types.has('single')).toBe(true);
    const pair = opts.find((o) => o.desc.type === 'pair')!;
    expect(pair.cards.length).toBe(2);
  });

  it('逢人配补成对子', () => {
    const opts = enumeratePlays(parseHand('H2 S5'), ctx(2)); // 级牌 2 → H2 逢人配
    const pair5 = opts.find((o) => o.desc.type === 'pair' && o.desc.keyRank === 5);
    expect(pair5).toBeTruthy();
    expect(pair5!.cards.length).toBe(2);
  });

  it('beatingPlays 过滤', () => {
    const opts = enumeratePlays(parseHand('S3 S5 S7'), ctx(2));
    const target = { type: 'single' as const, size: 1, keyRank: 5 };
    const hits = beatingPlays(opts, target, ctx(2));
    expect(hits.length).toBe(1);
    expect(hits[0].desc.keyRank).toBe(7);
  });

  it('identifyPlay 识别最佳牌型', () => {
    expect(identifyPlay(parseHand('S3 H3'), ctx(2))!.type).toBe('pair');
    expect(identifyPlay(parseHand('S3 H4'), ctx(2))).toBeNull();
    expect(identifyPlay(parseHand('S3 S4 S5 S6 S7'), ctx(2))!.type).toBe('straight-flush');
  });

  it('同组牌多种解释：跟牌按能压过的解释校验（逢人配）', () => {
    const c12 = ctx(12); // 级牌 Q → 红心 Q 为逢人配
    const cards = parseHand('S10 H10 SJ HJ H12 H12');
    const descs = identifyPlays(cards, c12);
    expect(descs.some((d) => d.type === 'consecutive-pairs' && d.keyRank === 12)).toBe(true);
    expect(descs.some((d) => d.type === 'steel-plate' && d.keyRank === 11)).toBe(true);
    // 上家出了三连对 4-5-6：这组牌按「三连对 10-J-Q」能压过
    const target = { type: 'consecutive-pairs' as const, size: 6, keyRank: 6 };
    expect(choosePlayDesc(cards, c12, target)!.type).toBe('consecutive-pairs');
    const d = mkDeal({
      hands: ['S10 H10 SJ HJ H12 H12', 'S3', 'S4', 'S5'],
      turn: 0,
      level: 12,
      lastPlay: { seat: 3, desc: target, cards: [] },
    });
    expect(validateDealAction(d, { kind: 'play', cards: d.hands[0] }, c12)).toBeNull();
  });
});

// ── 出牌流程 ──────────────────────────────────────────────
describe('flow：轮转 / 过牌 / 一圈结束', () => {
  it('逆时针轮转与过牌结束一圈', () => {
    let d = mkDeal({ hands: ['S3 H4', 'S5 H6', 'S7 H8', 'S9 S10'], turn: 0 });
    d = applyDealAction(d, { kind: 'play', cards: [cardAt(d.hands[0], 'spade', 3)] }, ctx(2));
    expect(d.turn).toBe(1);
    d = applyDealAction(d, { kind: 'play', cards: [cardAt(d.hands[1], 'spade', 5)] }, ctx(2));
    expect(d.turn).toBe(2);
    d = applyDealAction(d, { kind: 'pass' }, ctx(2));
    d = applyDealAction(d, { kind: 'pass' }, ctx(2));
    expect(d.turn).toBe(0);
    d = applyDealAction(d, { kind: 'pass' }, ctx(2));
    expect(d.lastPlay).toBeNull();
    expect(d.turn).toBe(1); // 最后出牌者领出
    expect(d.leader).toBe(1);
    expect(d.trickNo).toBe(2);
  });

  it('校验：领出时不能过牌', () => {
    const d = mkDeal({ hands: ['S3 H4', 'S5 H6', 'S7 H8', 'S9 S10'], turn: 0 });
    expect(validateDealAction(d, { kind: 'pass' }, ctx(2))).toBe('领出这一圈时不能过牌');
  });

  it('校验：非法牌型', () => {
    let d = mkDeal({ hands: ['S3 H4', 'S5 H6', 'S7 H8', 'S9 S10'], turn: 0 });
    d = applyDealAction(d, { kind: 'play', cards: [cardAt(d.hands[0], 'spade', 3)] }, ctx(2));
    const badCombo = validateDealAction(
      d,
      { kind: 'play', cards: [cardAt(d.hands[1], 'spade', 5), cardAt(d.hands[1], 'heart', 6)] },
      ctx(2),
    );
    expect(badCombo).toBe('这不是合法的牌型');
  });

  it('压不过：同型牌点不够', () => {
    const d = mkDeal({
      hands: ['S3 H4', 'S5 H6', 'S3 H8', 'S9 S10'],
      turn: 2,
      lastPlay: { seat: 1, desc: { type: 'single', size: 1, keyRank: 5 }, cards: [] },
    });
    const err = validateDealAction(d, { kind: 'play', cards: [cardAt(d.hands[2], 'spade', 3)] }, ctx(2));
    expect(err).toBe('牌点不够大，压不过上家的牌');
  });

  it('接风：出完者的最后一手无人压 → 搭档领出', () => {
    let d = mkDeal({ hands: ['S3', 'H5 H6', 'S7 H8', 'S9 S10'], turn: 0 });
    d = applyDealAction(d, { kind: 'play', cards: [cardAt(d.hands[0], 'spade', 3)] }, ctx(2));
    expect(d.finished).toEqual([0]);
    expect(d.turn).toBe(1);
    d = applyDealAction(d, { kind: 'pass' }, ctx(2));
    d = applyDealAction(d, { kind: 'pass' }, ctx(2));
    d = applyDealAction(d, { kind: 'pass' }, ctx(2));
    expect(d.lastPlay).toBeNull();
    expect(d.turn).toBe(2); // 搭档接风
    expect(d.leader).toBe(2);
  });

  it('双上：同队头游+二游 → 一副提前结束', () => {
    let d = mkDeal({ hands: ['S3', 'H5 D5', 'S4', 'H6 D6'], turn: 0 });
    d = applyDealAction(d, { kind: 'play', cards: [cardAt(d.hands[0], 'spade', 3)] }, ctx(2));
    expect(d.ended).toBe(false);
    expect(d.turn).toBe(1);
    d = applyDealAction(d, { kind: 'pass' }, ctx(2));
    d = applyDealAction(d, { kind: 'play', cards: [cardAt(d.hands[2], 'spade', 4)] }, ctx(2));
    expect(d.finished).toEqual([0, 2]);
    expect(d.ended).toBe(true);
  });

  it('三家出完 → 一副结束', () => {
    let d = mkDeal({ hands: ['S3', 'S4', 'S5', 'S6'], turn: 0 });
    d = applyDealAction(d, { kind: 'play', cards: d.hands[0].slice() }, ctx(2));
    d = applyDealAction(d, { kind: 'play', cards: d.hands[1].slice() }, ctx(2));
    expect(d.ended).toBe(false);
    d = applyDealAction(d, { kind: 'play', cards: d.hands[2].slice() }, ctx(2));
    expect(d.ended).toBe(true);
    expect(d.finished).toEqual([0, 1, 2]);
  });
});

// ── 进贡 / 还贡 / 抗贡 ────────────────────────────────────
describe('tribute：进贡 / 还贡 / 抗贡', () => {
  const c5 = ctx(5);

  it('进贡牌 = 最大牌，红心级牌除外', () => {
    const hand = parseHand('H5 S5 SA C3 D4');
    expect(largestTributeCard(hand, c5).id).toBe(cardAt(hand, 'spade', 5).id);
  });

  it('还贡范围：牌点 ≤10；全大于 10 还最小', () => {
    const a = allowedReturnCards(parseHand('S3 S10 SJ SQ SA 小 大'), c5);
    expect(a.map((c) => c.rank).sort((x, y) => x - y)).toEqual([3, 10]);
    const b = allowedReturnCards(parseHand('SJ SQ SK SA 小'), c5);
    expect(b.length).toBe(1);
    expect(b[0].rank).toBe(11);
  });

  it('autoReturnCard 还可还牌里最小的', () => {
    expect(autoReturnCard(parseHand('S3 S10 SA'), c5).rank).toBe(3);
  });

  it('单贡：下游 → 上游，还贡后下游领出', () => {
    const hands = [parseHand('SA S3'), parseHand('S7 H8'), parseHand('S9 S10'), parseHand('D4 C6')];
    const plan = planTribute([0, 1, 2, 3], hands, c5);
    expect(plan.kind).toBe('single');
    expect(plan.gifts.length).toBe(1);
    expect(plan.gifts[0].from).toBe(3);
    expect(plan.gifts[0].to).toBe(0);
    expect(plan.gifts[0].card.rank).toBe(6);
    expect(plan.returnSteps).toEqual([{ from: 0, to: 3 }]);
    expect(plan.leaderAfter).toBe(3);
  });

  it('抗贡：下游抓到两个大王', () => {
    const hands = [parseHand('SA S3'), parseHand('S7 H8'), parseHand('S9 S10'), parseHand('大 大 S4')];
    const plan = planTribute([0, 1, 2, 3], hands, c5);
    expect(plan.kind).toBe('anti');
    expect(plan.gifts.length).toBe(0);
    expect(plan.leaderAfter).toBe(0);
  });

  it('双贡：大牌归上游，小牌归搭档', () => {
    const hands = [
      parseHand('SA S3'),   // 0 头游
      parseHand('S7 H8'),   // 1 三游 (双下)
      parseHand('SK S4'),   // 2 搭档
      parseHand('S9 S10'),  // 3 末游
    ];
    const plan = planTribute([0, 2, 1, 3], hands, c5);
    expect(plan.kind).toBe('double');
    expect(plan.gifts.length).toBe(2);
    const toHead = plan.gifts.find((g) => g.to === 0)!;
    expect(toHead.from).toBe(3);
    expect(toHead.card.rank).toBe(10);
    const toPartner = plan.gifts.find((g) => g.to === 2)!;
    expect(toPartner.from).toBe(1);
    expect(plan.leaderAfter).toBe(3);
    expect(plan.returnSteps).toEqual([{ from: 0, to: 3 }, { from: 2, to: 1 }]);
  });

  it('双贡抗贡：双下方合计两个大王', () => {
    const hands = [parseHand('SA S3'), parseHand('大 S7'), parseHand('SK S4'), parseHand('大 S9')];
    const plan = planTribute([0, 2, 1, 3], hands, c5);
    expect(plan.kind).toBe('anti');
    expect(plan.leaderAfter).toBe(0);
  });

  it('双贡牌点相同 → 按顺时针方向进贡', () => {
    const hands = [
      parseHand('SA S3'),
      parseHand('C10 C4'),
      parseHand('SK S4'),
      parseHand('S10 S9'),
    ];
    const plan = planTribute([0, 2, 1, 3], hands, c5);
    expect(plan.kind).toBe('double');
    expect(plan.gifts.find((g) => g.to === 0)!.from).toBe(1);
    expect(plan.gifts.find((g) => g.to === 2)!.from).toBe(3);
  });
});

// ── 升级 / 过 A ───────────────────────────────────────────
describe('level：升级 / 过 A', () => {
  function endedDeal(finished: Seat[], level = 2, levelOwner: TeamId = 0): DealState {
    return mkDeal({ hands: ['S3', 'S4', 'S5', 'S6'], finished, ended: true, level, levelOwner });
  }

  it('搭档二游 +3（双上）', () => {
    const r = computeDealResult(endedDeal([0, 2]), [2, 2]);
    expect(r.delta).toBe(3);
    expect(r.winnerTeam).toBe(0);
    expect(r.levelsAfter).toEqual([5, 2]);
  });

  it('搭档三游 +2', () => {
    expect(computeDealResult(endedDeal([0, 1, 2]), [2, 2]).delta).toBe(2);
  });

  it('搭档下游 +1', () => {
    expect(computeDealResult(endedDeal([0, 1, 3]), [2, 2]).delta).toBe(1);
  });

  it('升级封顶 A', () => {
    const r = computeDealResult(endedDeal([0, 2], 13), [13, 5]);
    expect(r.levelsAfter[0]).toBe(14);
    expect(r.overA).toBe(false);
  });

  it('过 A：打 A 方头游且搭档不是下游', () => {
    const r = computeDealResult(endedDeal([0, 1, 2], 14), [14, 9]);
    expect(r.overA).toBe(true);
  });

  it('打 A 方搭档下游 → 不过 A（仍打 A）', () => {
    const r = computeDealResult(endedDeal([0, 1, 3], 14), [14, 9]);
    expect(r.overA).toBe(false);
    expect(r.levelsAfter[0]).toBe(14);
  });

  it('非打 A 方拿头游 → 升自己级数，不过 A', () => {
    const r = computeDealResult(endedDeal([1, 0, 3], 14, 0), [14, 3]);
    expect(r.overA).toBe(false);
    expect(r.winnerTeam).toBe(1);
    expect(r.levelsAfter).toEqual([14, 5]);
    expect(r.nextLevelOwner).toBe(1);
  });
});

// ── 发牌 ─────────────────────────────────────────────────
describe('dealHands', () => {
  it('4 家各 27 张，id 唯一，可复现', () => {
    const a = dealHands(1, 1);
    expect(a.map((h) => h.length)).toEqual([27, 27, 27, 27]);
    const ids = new Set(a.flat().map((c) => c.id));
    expect(ids.size).toBe(108);
    expect(dealHands(1, 1).flat().map((c) => c.id)).toEqual(a.flat().map((c) => c.id));
    expect(dealHands(2, 1).flat().map((c) => c.id)).not.toEqual(a.flat().map((c) => c.id));
  });
});

// ── AiView 掩码（AI 可观测信息） ─────────────────────────────
describe('AiView 掩码', () => {
  it('aiViewOf 只含可观测字段（seat / hand / lastPlay / handCounts / finished / played / history）', () => {
    const g = newGame({ mode: 'full', seed: 5 });
    const deal = g.deal!;
    const view = aiViewOf(deal, 1);
    expect(view.seat).toBe(1);
    expect(view.hand).toBe(deal.hands[1]);
    expect(view.lastPlay).toBeNull();
    expect(view.handCounts).toEqual([27, 27, 27, 27]);
    expect(view.finished).toEqual([]);
    expect(view.played).toEqual([]);
    expect(view.history).toEqual([]);
    expect('hands' in view).toBe(false);
    expect('openingHands' in view).toBe(false);
    expect('records' in view).toBe(false);
    expect(Object.keys(view).sort()).toEqual(
      ['finished', 'hand', 'handCounts', 'history', 'lastPlay', 'played', 'seat'],
    );
  });

  it('余牌数 / 待压牌 / 已出牌(played) 随局面更新', () => {
    const g0 = newGame({ mode: 'single', seed: 7, singleLevel: 2 });
    const deal0 = g0.deal!;
    const act = suggestAction(aiViewOf(deal0, 0), ctx(deal0.level));
    expect(act.kind).toBe('play');
    const res = applyGameAction(g0, act);
    expect(res.error).toBeNull();
    const d1 = res.game.deal!;
    const v1 = aiViewOf(d1, 1);
    expect(v1.lastPlay).not.toBeNull();
    expect(v1.lastPlay!.seat).toBe(0);
    expect(v1.handCounts[0]).toBe(act.kind === 'play' ? 27 - act.cards.length : 27);
    expect(v1.handCounts[1]).toBe(27);
    expect(v1.played.length).toBe(act.kind === 'play' ? act.cards.length : 0);
    // S5：公开历史（history）逐手记录 play / pass + 牌型
    expect(v1.history.length).toBe(1);
    expect(v1.history[0].seat).toBe(0);
    expect(v1.history[0].kind).toBe('play');
    expect(v1.history[0].cards.length).toBe(v1.played.length);
    expect(v1.history[0].desc).not.toBeNull();
  });
});

// ── 全 AI 模拟整局 ─────────────────────────────────────────
function playAll(game: GameState): GameState {
  let g = game;
  let guard = 0;
  while (g.phase !== 'game-end' && guard < 60000) {
    guard++;
    if (g.phase === 'playing') {
      const deal = g.deal!;
      if (deal.turn === 0) {
        const act = suggestAction(aiViewOf(deal, 0), { level: deal.level, variantId: 'official' });
        const res = applyGameAction(g, act);
        expect(res.error).toBeNull();
        g = res.game;
      } else {
        g = aiAct(g);
      }
    } else if (g.phase === 'deal-end') {
      g = startNextDeal(g);
    } else if (g.phase === 'tribute') {
      const t = g.tribute!;
      const allowed = allowedReturnCards(t.hands[0], { level: t.level, variantId: 'official' });
      const res = submitReturn(g, allowed[0].id);
      expect(res.error).toBeNull();
      g = res.game;
    }
  }
  return g;
}

describe('全 AI 模拟整局', () => {
  it('newGame full 开局状态正确', () => {
    const g = newGame({ mode: 'full', seed: 1 });
    expect(g.phase).toBe('playing');
    expect(g.deal!.level).toBe(2);
    expect(g.deal!.turn).toBe(0);
    expect(g.deal!.hands.map((h) => h.length)).toEqual([27, 27, 27, 27]);
    expect(g.levels).toEqual([2, 2]);
  });

  it('单副快速模式：指定级牌', () => {
    const g = newGame({ mode: 'single', seed: 3, singleLevel: 7 });
    expect(g.phase).toBe('playing');
    expect(g.deal!.level).toBe(7);
    expect(g.deal!.turn).toBe(0);
    expect(g.deal!.hands.map((h) => h.length)).toEqual([27, 27, 27, 27]);
  });

  it('applyGameAction 非法操作返回 error', () => {
    const g = newGame({ mode: 'full', seed: 1 });
    const res = applyGameAction(g, { kind: 'pass' });
    expect(res.error).toBe('领出这一圈时不能过牌');
  });

  it('seed=42 全 AI 能打过 A 并结束（防死循环）', () => {
    const g = playAll(newGame({ mode: 'full', seed: 42 }));
    expect(g.phase).toBe('game-end');
    expect(g.winner === 0 || g.winner === 1).toBe(true);
    expect(g.records.length).toBeGreaterThan(1);
    const last = g.records[g.records.length - 1];
    expect(last.result.overA).toBe(true);
  });

  it('确定性：同 seed 两次模拟记录一致', () => {
    const a = playAll(newGame({ mode: 'full', seed: 7 }));
    const b = playAll(newGame({ mode: 'full', seed: 7 }));
    expect(JSON.stringify(a.records)).toBe(JSON.stringify(b.records));
    expect(a.winner).toBe(b.winner);
  });
});
