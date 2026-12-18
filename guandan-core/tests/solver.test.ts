import { describe, it, expect } from 'vitest';
import { parseHand } from '../src/cards';
import { solve } from '../src/solver';
import { stateFromCards, generateCandidates, firstNonZeroIdx } from '../src/rule';
import type { RuleContext } from '../src/types';

const ctx: RuleContext = { level: 2, variantId: 'official' };
const mh = (s: string): number => solve(parseHand(s), ctx, { k: 3, timeoutMs: 4000 }).minHands;

describe('solve minHands', () => {
  it('单顺', () => expect(mh('S3 S4 S5 S6 S7')).toBe(1));
  it('三带二', () => expect(mh('S3 H3 C3 S4 H4')).toBe(1));
  it('三连对', () => expect(mh('S3 H3 S4 H4 C5 D5')).toBe(1));
  it('钢板', () => expect(mh('S5 H5 C5 S6 H6 C6')).toBe(1));
  it('炸弹', () => expect(mh('S3 H3 C3 D3')).toBe(1));
  it('散单 5 张', () => expect(mh('S3 S5 S7 S9 SJ')).toBe(5));
  it('两个炸弹', () => expect(mh('S3 H3 C3 D3 S4 H4 C4 D4')).toBe(2));
  it('逢人配补顺子', () => expect(mh('H2 S3 S4 S5 S6')).toBe(1));
  it('逢人配补三张', () => expect(mh('H2 S5 H5')).toBe(1));
  it('A 低顺子', () => expect(mh('SA S2 S3 S4 S5')).toBe(1));
  it('A 高顺子', () => expect(mh('S10 SJ SQ SK SA')).toBe(1));
});

describe('solve result shape', () => {
  it('solutions ≤ k 且非空', () => {
    const res = solve(parseHand('S3 H3 S4 H4'), ctx, { k: 2 });
    expect(res.solutions.length).toBeGreaterThan(0);
    expect(res.solutions.length).toBeLessThanOrEqual(2);
    expect(res.minHands).toBe(2);
    expect(res.truncated).toBe(false);
  });
});

describe('去重：同花顺不再计为顺子', () => {
  it('solve 的最优解不出现 straight 版本', () => {
    const res = solve(parseHand('S3 S4 S5 S6 S7'), ctx, { k: 3 });
    expect(res.minHands).toBe(1);
    expect(res.solutions.length).toBe(1);
    expect(res.solutions[0][0].type).toBe('straight-flush');
  });
});

describe('次目标 secondary（字典序）', () => {
  it('keep-bombs：同手数下优先保留炸弹', () => {
    const hand = parseHand('S3 H3 C3 D3 S4 H4');
    const res = solve(hand, ctx, { k: 1, secondary: 'keep-bombs' });
    expect(res.minHands).toBe(2);
    expect(res.secondaryValue).toBe(1);
    expect(res.solutions[0].some((c) => c.type === 'bomb')).toBe(true);
  });

  it('control-cards：同手数下优先保留控制牌', () => {
    const hand = parseHand('S2 S3 S4 S5 S6 S7 SA');
    const res = solve(hand, ctx, { k: 1, secondary: 'control-cards' });
    expect(res.minHands).toBe(3);
    expect(res.secondaryValue).toBe(2);
  });

  it('none：secondaryValue = 0', () => {
    const res = solve(parseHand('S3 S4 S5 S6 S7'), ctx, { k: 1 });
    expect(res.secondaryValue).toBe(0);
  });

  it('value：同手数下按综合价值（含组合基础）', () => {
    const res = solve(parseHand('S3 H3 C3 D3 S4 H4'), ctx, { k: 1, secondary: 'value' });
    expect(res.minHands).toBe(2);
    expect(res.secondaryValue).toBe(60 + 3 + 4 + 3); // 炸弹 + 对 4 组合基础
  });
});

describe('解去重：仅花色不同、数字相同 → 同一组合', () => {
  it('花色分配不同的等价解合并（同一数字多重集）', () => {
    const hand = parseHand('C7 H8 D4 H7 HK C5 S6 H10');
    const res = solve(hand, ctx, { k: 5 });
    expect(res.minHands).toBe(4);
    expect(res.solutions.length).toBe(1);
  });

  it('同花顺与普通顺子仍为不同牌型', () => {
    const res = solve(parseHand('S3 S4 S5 S6 S7'), ctx, { k: 3 });
    expect(res.solutions[0][0].type).toBe('straight-flush');
  });
});

describe('综合分 objective=score（价值可权衡手数）', () => {
  it('级牌 2：222AA 不如 222+AA', () => {
    const hand = parseHand('S2 C2 D2 SA HA');
    const res = solve(hand, ctx, { k: 1, objective: 'score' });
    expect(res.minHands).toBe(1);
    expect(res.bestScore).toBe(-13);
    expect(res.solutions[0].length).toBe(2);
  });

  it('保留炸弹有时比少一手更好', () => {
    // 手牌：5555 66 44；最少手数方案=三连对 445566 + 对5（2 手，价值 6+9+3+5=23 → −77）；
    // 综合分最优=炸弹 5555 + 对4 + 对6（3 手，价值 65+4+6 + 3+3 = 81 → −69）
    const hand = parseHand('S5 H5 C5 D5 H6 H4 S6 C4');
    const res = solve(hand, ctx, { k: 1, objective: 'score' });
    expect(res.minHands).toBe(2);
    expect(res.bestScore).toBe(-69);
    expect(res.solutions[0].length).toBe(3);
    expect(res.solutions[0].some((c) => c.type === 'bomb')).toBe(true);
  });
});

describe('顺子类花色分配枚举', () => {
  it('同 rank 多花色 → 多个顺子候选（同花顺覆盖同花色顺子）', () => {
    const hand = parseHand('S3 S4 H4 S5 S6 S7');
    const st = stateFromCards(hand, ctx);
    const pivot = firstNonZeroIdx(st);
    const seq = generateCandidates(st, pivot, ctx).filter((c) => c.type === 'straight' || c.type === 'straight-flush');
    const keys = new Set(seq.map((c) => c.use.join(',')));
    expect(keys.size).toBeGreaterThan(1);
  });
});
