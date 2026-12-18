import { describe, it, expect } from 'vitest';
import { parseHand } from '../src/cards';
import { evaluate, EVAL_WEIGHTS, computeReturnValue, groupBreakdowns, valueOfEvaluation } from '../src/evaluate';
import { difficultyTier } from '../src/difficulty';
import type { RuleContext } from '../src/types';

const ctx: RuleContext = { level: 2, variantId: 'official' };

describe('evaluate v0', () => {
  it('权重 v3', () => expect(EVAL_WEIGHTS).toEqual({ WH: 50, WC: 10, WB: 60, WR: 1, WRET: 1, WG: 1, WS: 1 }));

  it('炸弹 → bombValue 1 + 牌点 3', () => {
    const e = evaluate([parseHand('S3 H3 C3 D3')], ctx);
    expect(e.hands).toBe(1);
    expect(e.bombValue).toBe(1);
    expect(e.rankValue).toBe(3);
    expect(e.score).toBe(-50 + 60 + 3);
  });

  it('A 单张计入控制牌 + 牌点 14', () => {
    const e = evaluate([parseHand('SA')], ctx);
    expect(e.controlCards).toBe(1);
    expect(e.rankValue).toBe(14);
    expect(e.score).toBe(-50 + 10 + 14);
  });

  it('级牌计入控制牌（level=5）', () => {
    const c5: RuleContext = { level: 5, variantId: 'official' };
    const e = evaluate([parseHand('S5')], c5);
    expect(e.controlCards).toBe(1);
    expect(e.rankValue).toBe(15);
  });

  it('小对子无控制牌，牌点 3 计价值，无回手扣 5', () => {
    const e = evaluate([parseHand('S3 H3')], ctx);
    expect(e.controlCards).toBe(0);
    expect(e.rankValue).toBe(3);
    expect(e.groupBaseValue).toBe(3); // 对子基础值（v3）
    expect(e.returnValue).toBe(-5);
    expect(e.score).toBe(-50 + 3 + 3 - 5);
  });

  it('v3：单张碎片负债按序位分档', () => {
    const s3 = evaluate([parseHand('S3')], ctx);
    expect(s3.groupBaseValue).toBe(1);
    expect(s3.residueValue).toBe(14); // p=3 → 5 + (12 − 3)
    expect(s3.score).toBe(-50 + 1 + 3 - 14 - 5);
    const sk = evaluate([parseHand('SK')], ctx);
    expect(sk.residueValue).toBe(3); // K → 3
    expect(s3.residueValue).toBeGreaterThan(sk.residueValue);
    expect(evaluate([parseHand('SA')], ctx).residueValue).toBe(1); // A → 1
    const c5: RuleContext = { level: 5, variantId: 'official' };
    expect(evaluate([parseHand('S5')], c5).residueValue).toBe(0); // 级牌不作为碎片
  });

  it('v3：组合层级基础值按牌型累计', () => {
    expect(evaluate([parseHand('S2 H3 C4 D5 S6')], ctx).groupBaseValue).toBe(6); // 顺子
    expect(evaluate([parseHand('S3 H3')], ctx).groupBaseValue).toBe(3); // 对子
    expect(evaluate([parseHand('S3 H3 C3')], ctx).groupBaseValue).toBe(5); // 三同张
  });

  it('v3：groupBreakdowns 逐组合计 = 价值 − 回手分', () => {
    const groups = ['S5 H5 C5 D5', 'SA HA', 'S3', 'S6 H7 C8 D9 S10'].map(parseHand);
    const e = evaluate(groups, ctx);
    const bds = groupBreakdowns(groups, ctx);
    expect(bds.length).toBe(4);
    expect(bds.reduce((s, b) => s + b.total, 0))
      .toBe(valueOfEvaluation(e) - EVAL_WEIGHTS.WRET * e.returnValue);
    expect(bds[0].bomb).toBe(60); // 4 炸
    expect(bds[1].control).toBe(20); // 对 A
    expect(bds[2].residue).toBe(-14); // 单张 3
    expect(bds[3].groupBase).toBe(6); // 顺子
  });

  it('回手细分：4→8 回手分 < 4→K', () => {
    const low = computeReturnValue([{ type: 'single', size: 1, keyRank: 4 }, { type: 'single', size: 1, keyRank: 8 }], ctx);
    expect(low.returnValue).toBe(4);
    const high = computeReturnValue([{ type: 'single', size: 1, keyRank: 4 }, { type: 'single', size: 1, keyRank: 13 }], ctx);
    expect(high.returnValue).toBe(9);
    expect(low.returnValue).toBeLessThan(high.returnValue);
  });

  it('无回手启动扣分；炸弹可作回手', () => {
    const none = computeReturnValue([{ type: 'single', size: 1, keyRank: 4 }], ctx);
    expect(none.returnValue).toBe(-5);
    const withBomb = computeReturnValue([
      { type: 'single', size: 1, keyRank: 4 },
      { type: 'bomb', size: 4, keyRank: 3 },
    ], ctx);
    expect(withBomb.returnValue).toBe(10 + 3);
    expect(withBomb.startersWithReturn).toBe(1);
  });

  it('牌点大小计入价值：23456 < 34567', () => {
    const low = evaluate([parseHand('S2 H3 C4 D5 S6')], ctx);
    const high = evaluate([parseHand('S3 H4 C5 D6 S7')], ctx);
    expect(low.rankValue).toBe(6);
    expect(high.rankValue).toBe(7);
    expect(low.score).toBeLessThan(high.score);
  });

  it('级牌 5 时 A2345 牌点值仍为 5（不顺延成级牌 15）', () => {
    const c5: RuleContext = { level: 5, variantId: 'official' };
    const e = evaluate([parseHand('SA H2 C3 D4 S5')], c5);
    expect(e.rankValue).toBe(5);
  });

  it('难度档位阈值', () => {
    expect(difficultyTier(79)).toBe(1);
    expect(difficultyTier(80)).toBe(2);
    expect(difficultyTier(120)).toBe(3);
    expect(difficultyTier(160)).toBe(4);
    expect(difficultyTier(200)).toBe(5);
  });
});
