import type { Card, ComboDesc, ComboType, RuleContext } from './types';
import { priorityOf, rankStrengthOf, recognize, isBombType, bombPowerOf } from './rule';

export interface Evaluation {
  readonly hands: number;
  readonly controlCards: number;
  readonly bombValue: number;
  readonly rankValue: number;
  /** 组合层级基础值（v3；见 wiki/synthesis/拆牌价值评判-v3.md） */
  readonly groupBaseValue: number;
  /** 单张碎片负债（v3；正数，从 score 中扣减） */
  readonly residueValue: number;
  readonly returnValue: number;
  readonly startersWithReturn: number;
  readonly startersWithoutReturn: number;
  readonly score: number;
}

/**
 * 校准 v3 权重（wiki/synthesis/拆牌价值评判-v3.md）：
 * 三块结构 score = −WH·H + [WG·groupBase + WR·rank + WB·bomb − WS·residue] + [WC·C + WRET·回手]
 * WH=50 → 1 手 ≈ 4 张炸弹价值的 5/6 左右，可被炸弹/控制牌权衡
 */
export const EVAL_WEIGHTS = { WH: 50, WC: 10, WB: 60, WR: 1, WRET: 1, WG: 1, WS: 1 } as const;

/** 牌型层级基础值（参考 DanKS GROUP_VALUE_BASE 压缩到本评分尺度；炸弹族由 bombValue 覆盖，不重复计） */
export const GROUP_BASE: Record<ComboType, number> = {
  single: 1,
  pair: 3,
  triple: 5,
  'full-house': 7,
  straight: 6,
  'consecutive-pairs': 9,
  'steel-plate': 10,
  bomb: 0,
  'straight-flush': 0,
  'joker-bomb': 0,
};

/** 单张碎片负债（按序位分档，参考 DanKS residue_penalty）：孤立小单张的隐性成本 */
export function singleDebt(priority: number): number {
  if (priority >= 15) return 0; // 级牌 / 王：仍是控制牌
  if (priority >= 14) return 1; // A
  if (priority >= 12) return 3; // Q / K
  return 5 + (12 - priority); // J 及以下：3→14 … J→6
}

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
  let groupBaseValue = 0;
  let residueValue = 0;
  const threshold = priorityOf(14, ctx.level); // A 的序位（含级牌/王）
  const descs: ComboDesc[] = [];

  for (const g of groups) {
    const interps = recognize(g, ctx);
    if (interps.length === 0) continue;
    const best = interps.reduce((a, b) => (a.power >= b.power ? a : b));
    descs.push({ type: best.type, size: g.length, keyRank: best.keyRank });

    // 牌点大小：每个牌型按比较用主牌点计入（23456→6，34567→7；A2345→5，级牌在顺子中作原牌点）
    rankValue += rankStrengthOf(best.type, best.keyRank, ctx.level);
    // 牌型层级基础值（v3）
    groupBaseValue += GROUP_BASE[best.type] ?? 0;
    // 单张碎片负债（v3）：孤立小单张的隐性成本
    if (best.type === 'single') residueValue += singleDebt(priorityOf(best.keyRank, ctx.level));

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
    + EVAL_WEIGHTS.WR * rankValue + EVAL_WEIGHTS.WRET * ret.returnValue
    + EVAL_WEIGHTS.WG * groupBaseValue - EVAL_WEIGHTS.WS * residueValue;
  return {
    hands, controlCards, bombValue, rankValue, groupBaseValue, residueValue,
    returnValue: ret.returnValue,
    startersWithReturn: ret.startersWithReturn,
    startersWithoutReturn: ret.startersWithoutReturn,
    score,
  };
}

/** 价值部分（不含手数成本）= score + WH·hands */
export function valueOfEvaluation(ev: Evaluation): number {
  return ev.score + EVAL_WEIGHTS.WH * ev.hands;
}

export interface GroupBreakdown {
  readonly type: ComboType;
  readonly keyRank: number;
  /** 以下为加权贡献（分） */
  readonly groupBase: number;
  readonly rank: number;
  readonly bomb: number;
  readonly control: number;
  /** 单张碎片负债（负数） */
  readonly residue: number;
  readonly total: number;
}

/** 逐组价值分解（v3 价值分解面板用）：与 evaluate 的分项口径一致，但不含回手分 */
export function groupBreakdowns(groups: readonly (readonly Card[])[], ctx: RuleContext): GroupBreakdown[] {
  const threshold = priorityOf(14, ctx.level);
  const out: GroupBreakdown[] = [];
  for (const g of groups) {
    const interps = recognize(g, ctx);
    if (interps.length === 0) continue;
    const best = interps.reduce((a, b) => (a.power >= b.power ? a : b));
    const groupBase = EVAL_WEIGHTS.WG * (GROUP_BASE[best.type] ?? 0);
    const rank = EVAL_WEIGHTS.WR * rankStrengthOf(best.type, best.keyRank, ctx.level);
    let bomb = 0;
    let control = 0;
    if (isBombType(best.type)) {
      bomb = EVAL_WEIGHTS.WB * bombPowerOf({ type: best.type, size: g.length, keyRank: 0 });
    } else if (best.type === 'single' || best.type === 'pair' || best.type === 'triple') {
      for (const c of g) {
        if (priorityOf(c.rank, ctx.level) >= threshold) control += EVAL_WEIGHTS.WC;
      }
    }
    const residue = best.type === 'single' ? -EVAL_WEIGHTS.WS * singleDebt(priorityOf(best.keyRank, ctx.level)) : 0;
    out.push({
      type: best.type, keyRank: best.keyRank,
      groupBase, rank, bomb, control, residue,
      total: groupBase + rank + bomb + control + residue,
    });
  }
  return out;
}
