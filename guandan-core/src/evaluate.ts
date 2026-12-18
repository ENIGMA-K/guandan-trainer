import type { Card, ComboDesc, RuleContext } from './types';
import { priorityOf, rankStrengthOf, recognize, isBombType, bombPowerOf } from './rule';

export interface Evaluation {
  readonly hands: number;
  readonly controlCards: number;
  readonly bombValue: number;
  readonly rankValue: number;
  readonly returnValue: number;
  readonly startersWithReturn: number;
  readonly startersWithoutReturn: number;
  readonly score: number;
}

/** 校准 v0 权重（wiki/synthesis/评分与难度-校准.md §2）；WH=50 → 1 手 ≈ 4 张炸弹价值的 5/6 左右，可被炸弹/控制牌权衡 */
export const EVAL_WEIGHTS = { WH: 50, WC: 10, WB: 60, WR: 1, WRET: 1 } as const;

/** 无回手的启动牌扣分 */
export const RETURN_PENALTY = 5;
/** 炸弹回手的基础分（另加炸弹牌点） */
export const BOMB_RETURN_BASE = 10;

export interface ReturnBreakdown {
  readonly returnValue: number;
  readonly startersWithReturn: number;
  readonly startersWithoutReturn: number;
}

/**
 * 回手细分：对每个“启动牌”（非控制、非炸弹的普通牌型）：
 *  - 找拆法中能压它的回手牌：同牌型+同张数更高，或任意炸弹族
 *  - 有回手：取所有回手里最高分；同型 = 牌点差（4→8=4，4→K=9），炸弹 = 10 + 炸弹牌点
 *  - 无回手：−RETURN_PENALTY
 */
export function computeReturnValue(descs: readonly ComboDesc[], ctx: RuleContext): ReturnBreakdown {
  const threshold = priorityOf(14, ctx.level);
  let returnValue = 0;
  let startersWithReturn = 0;
  let startersWithoutReturn = 0;

  // 先标记“充当回手”的组合：同牌型同张数里存在更低（且属启动区）的组合，就归为回手牌、不再当启动牌计
  const servesAsReturn = new Array<boolean>(descs.length).fill(false);
  for (let k = 0; k < descs.length; k++) {
    const kd = descs[k];
    if (isBombType(kd.type)) { servesAsReturn[k] = true; continue; }
    const kp = rankStrengthOf(kd.type, kd.keyRank, ctx.level);
    for (let j = 0; j < descs.length; j++) {
      if (j === k) continue;
      const jd = descs[j];
      if (isBombType(jd.type)) continue;
      if (jd.type !== kd.type || jd.size !== kd.size) continue;
      const jp = rankStrengthOf(jd.type, jd.keyRank, ctx.level);
      if (jp < kp && jp < threshold) { servesAsReturn[k] = true; break; }
    }
  }

  for (let i = 0; i < descs.length; i++) {
    const s = descs[i];
    if (isBombType(s.type)) continue; // 炸弹是回手牌
    const sp = rankStrengthOf(s.type, s.keyRank, ctx.level);
    if (sp >= threshold) continue; // A/级牌/王等控制牌不算启动牌
    if (servesAsReturn[i]) continue; // 本手已充当别人的回手牌

    let best: number | null = null;
    for (let j = 0; j < descs.length; j++) {
      if (i === j) continue;
      const r = descs[j];
      if (isBombType(r.type)) {
        const sc = BOMB_RETURN_BASE + priorityOf(r.keyRank, ctx.level);
        if (best === null || sc > best) best = sc;
      } else if (r.type === s.type && r.size === s.size) {
        const rp = rankStrengthOf(r.type, r.keyRank, ctx.level);
        if (rp > sp) {
          const sc = rp - sp;
          if (best === null || sc > best) best = sc;
        }
      }
    }
    if (best === null) {
      startersWithoutReturn += 1;
      returnValue -= RETURN_PENALTY;
    } else {
      startersWithReturn += 1;
      returnValue += best;
    }
  }
  return { returnValue, startersWithReturn, startersWithoutReturn };
}

export function evaluate(groups: readonly (readonly Card[])[], ctx: RuleContext): Evaluation {
  let controlCards = 0;
  let bombValue = 0;
  let rankValue = 0;
  const threshold = priorityOf(14, ctx.level); // A 的序位（含级牌/王）
  const descs: ComboDesc[] = [];

  for (const g of groups) {
    const interps = recognize(g, ctx);
    if (interps.length === 0) continue;
    const best = interps.reduce((a, b) => (a.power >= b.power ? a : b));
    descs.push({ type: best.type, size: g.length, keyRank: best.keyRank });

    // 牌点大小：每个牌型按比较用主牌点计入（23456→6，34567→7；A2345→5，级牌在顺子中作原牌点）
    rankValue += rankStrengthOf(best.type, best.keyRank, ctx.level);

    if (isBombType(best.type)) {
      bombValue += bombPowerOf({ type: best.type, size: g.length, keyRank: 0 });
    } else if (best.type === 'single' || best.type === 'pair' || best.type === 'triple') {
      for (const c of g) {
        if (priorityOf(c.rank, ctx.level) >= threshold) controlCards += 1;
      }
    }
  }

  const ret = computeReturnValue(descs, ctx);
  const hands = groups.length;
  const score = -EVAL_WEIGHTS.WH * hands + EVAL_WEIGHTS.WC * controlCards + EVAL_WEIGHTS.WB * bombValue
    + EVAL_WEIGHTS.WR * rankValue + EVAL_WEIGHTS.WRET * ret.returnValue;
  return {
    hands, controlCards, bombValue, rankValue,
    returnValue: ret.returnValue,
    startersWithReturn: ret.startersWithReturn,
    startersWithoutReturn: ret.startersWithoutReturn,
    score,
  };
}
