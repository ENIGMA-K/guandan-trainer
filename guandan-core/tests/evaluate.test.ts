import { describe, it, expect } from 'vitest';
import { parseHand } from '../src/cards';
import { evaluate, EVAL_WEIGHTS, computeReturnValue } from '../src/evaluate';
import { difficultyTier } from '../src/difficulty';
import type { RuleContext } from '../src/types';

const ctx: RuleContext = { level: 2, variantId: 'official' };

describe('evaluate v0', () => {
  it('权重 v0', () => expect(EVAL_WEIGHTS).toEqual({ WH: 50, WC: 10, WB: 60, WR: 1, WRET: 1 }));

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
    expect(e.returnValue).toBe(-5);
    expect(e.score).toBe(-50 + 3 - 5);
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
