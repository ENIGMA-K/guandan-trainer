import { describe, it, expect } from 'vitest';
import { card, parseHand } from '../src/cards';
import { recognize, beats, priorityOf, validateDecomposition } from '../src/rule';
import type { ComboDesc, ComboType, RuleContext } from '../src/types';

const ctx: RuleContext = { level: 2, variantId: 'official' };
const d = (type: ComboType, keyRank: number, size: number): ComboDesc => ({ type, keyRank, size });
const types = (s: string): ComboType[] => recognize(parseHand(s), ctx).map((x) => x.type);

describe('priorityOf（官方牌点序）', () => {
  it('大王 17 > 小王 16 > 级牌 15 > A 14 > K 13', () => {
    expect(priorityOf(16, 2)).toBe(17);
    expect(priorityOf(15, 2)).toBe(16);
    expect(priorityOf(2, 2)).toBe(15);
    expect(priorityOf(14, 2)).toBe(14);
    expect(priorityOf(13, 2)).toBe(13);
  });
});

describe('recognize', () => {
  it('single / pair / triple', () => {
    expect(types('S3')).toContain('single');
    expect(types('S3 H3')).toContain('pair');
    expect(types('S3 H3 C3')).toContain('triple');
  });
  it('full-house', () => expect(types('S3 H3 C3 S4 H4')).toContain('full-house'));
  it('straight 3-7（混花色）', () => expect(types('S3 H4 C5 D6 S7')).toEqual(['straight']));
  it('straight A-2-3-4-5 (A low)', () => expect(types('SA S2 C3 D4 S5')).toEqual(['straight']));
  it('straight 10-J-Q-K-A', () => expect(types('S10 HJ CQ DK SA')).toEqual(['straight']));
  it('invalid J-Q-K-A-2 (no wrap)', () => expect(types('SJ SQ SK SA S2')).toEqual([]));
  it('consecutive-pairs', () => expect(types('S3 H3 S4 H4 C5 D5')).toContain('consecutive-pairs'));
  it('two pairs is not consecutive-pairs', () => expect(types('S3 H3 S4 H4')).not.toContain('consecutive-pairs'));
  it('steel-plate', () => expect(types('S5 H5 C5 S6 H6 C6')).toContain('steel-plate'));
  it('bomb 4 张', () => expect(types('S3 H3 C3 D3')).toContain('bomb'));
  it('bomb 5 张', () => expect(types('S4 H4 C4 D4 S4')).toContain('bomb'));
  it('straight-flush（不再重复计为顺子）', () => expect(types('S3 S4 S5 S6 S7')).toEqual(['straight-flush']));
  it('joker-bomb（四大天王）', () => {
    const ts = recognize([card('joker', 15), card('joker', 15), card('joker', 16), card('joker', 16)], ctx);
    expect(ts.map((x) => x.type)).toContain('joker-bomb');
  });
  it('wild completes straight（混花色）', () => expect(types('H2 S3 H4 C5 D6')).toContain('straight'));
  it('wild 单花色顺子 → 同花顺优先', () => expect(types('H2 S3 S4 S5 S6')).toEqual(['straight-flush']));
  it('wild completes triple', () => expect(types('H2 S5 H5')).toContain('triple'));
  it('wild single = level single', () => expect(types('H2')).toContain('single'));
  it('2 wilds = pair', () => expect(types('H2 H2')).toContain('pair'));
  it('wild cannot form joker-bomb', () => {
    const ts = recognize([card('joker', 16), card('joker', 16), card('heart', 2), card('heart', 2)], ctx);
    expect(ts.map((x) => x.type)).not.toContain('joker-bomb');
  });
});

describe('beats', () => {
  it('plain 同牌型比较', () => {
    expect(beats(d('pair', 14, 2), d('pair', 13, 2), ctx)).toBe(true);
    expect(beats(d('pair', 13, 2), d('pair', 14, 2), ctx)).toBe(false);
    expect(beats(d('single', 3, 1), d('pair', 3, 2), ctx)).toBe(false);
  });
  it('full-house 只比三同张', () => {
    // level=2 时 2 是级牌（priority 15），故用 4 vs 3 测普通序
    expect(beats(d('full-house', 4, 5), d('full-house', 3, 5), ctx)).toBe(true);
  });
  it('straight 比较', () => {
    expect(beats(d('straight', 6, 5), d('straight', 5, 5), ctx)).toBe(true);
  });
  it('级牌 > A', () => {
    const c5: RuleContext = { level: 5, variantId: 'official' };
    expect(beats(d('single', 5, 1), d('single', 14, 1), c5)).toBe(true);
  });
  it('级牌 5 时顺子仍按原牌点：A2345 最小', () => {
    const c5: RuleContext = { level: 5, variantId: 'official' };
    expect(beats(d('straight', 5, 5), d('straight', 10, 5), c5)).toBe(false);
    expect(beats(d('straight', 6, 5), d('straight', 5, 5), c5)).toBe(true);
  });
  it('炸弹阶梯', () => {
    expect(beats(d('bomb', 3, 4), d('single', 14, 1), ctx)).toBe(true);
    expect(beats(d('bomb', 3, 5), d('bomb', 14, 4), ctx)).toBe(true);
    expect(beats(d('straight-flush', 5, 5), d('bomb', 14, 5), ctx)).toBe(true);
    expect(beats(d('straight-flush', 5, 5), d('bomb', 14, 6), ctx)).toBe(false);
    expect(beats(d('bomb', 14, 6), d('straight-flush', 14, 5), ctx)).toBe(true);
    expect(beats(d('joker-bomb', 16, 4), d('bomb', 14, 8), ctx)).toBe(true);
    expect(beats(d('bomb', 14, 8), d('joker-bomb', 16, 4), ctx)).toBe(false);
  });
});

describe('validateDecomposition', () => {
  it('合法分组', () => {
    const hand = parseHand('S3 H3 S4 S5');
    const groups = [[hand[0], hand[1]], [hand[2]], [hand[3]]];
    expect(validateDecomposition(hand, groups, ctx)).toEqual([]);
  });
  it('uncovered-card', () => {
    const hand = parseHand('S3 H3 S4 S5');
    expect(validateDecomposition(hand, [[hand[0], hand[1]]], ctx).some((e) => e.code === 'uncovered-card')).toBe(true);
  });
  it('invalid-combo', () => {
    const hand = parseHand('S3 H3 S4 S5');
    const groups = [[hand[0], hand[2]], [hand[1]], [hand[3]]]; // S3+S4 不是对子
    expect(validateDecomposition(hand, groups, ctx).some((e) => e.code === 'invalid-combo')).toBe(true);
  });
  it('duplicate-card', () => {
    const hand = parseHand('S3 H3 S4');
    const groups = [[hand[0], hand[1]], [hand[0], hand[2]]];
    expect(validateDecomposition(hand, groups, ctx).some((e) => e.code === 'duplicate-card')).toBe(true);
  });
});
