// 升级 / 过 A / 下一副级牌（官方竞赛规则 第二条 12–14）

import {
  partnerOf, teamOf,
  type DealResult, type DealState, type Seat,
} from './types';

export const MAX_LEVEL = 14; // A

/** 游数顺序：finished（头游→）后补上未出完的座位 */
export function orderOfDeal(deal: DealState): Seat[] {
  const rest = ([0, 1, 2, 3] as Seat[]).filter((s) => !deal.finished.includes(s));
  return [...deal.finished, ...rest];
}

/**
 * 一副牌结束后的结算：
 * - 搭档二游升 3 级 / 三游升 2 级 / 下游升 1 级（只有上游方升级）
 * - 封顶 A（A 级必打）
 * - 过 A：打 A 级的一方头游，且搭档不是下游
 * - 下一副级牌 = 上副头游方（升级后）的级数
 */
export function computeDealResult(
  deal: DealState,
  levelsBefore: readonly [number, number],
): DealResult {
  const order = orderOfDeal(deal);
  const winnerTeam = teamOf(order[0]);
  const partnerIdx = order.indexOf(partnerOf(order[0]));
  const delta = partnerIdx === 3 ? 1 : partnerIdx === 2 ? 2 : 3;

  const before = levelsBefore[winnerTeam];
  const newLevel = Math.min(MAX_LEVEL, before + delta);
  const levelsAfter: [number, number] =
    winnerTeam === 0 ? [newLevel, levelsBefore[1]] : [levelsBefore[0], newLevel];

  const overA = deal.level === MAX_LEVEL && winnerTeam === deal.levelOwner && partnerIdx !== 3;

  return {
    order,
    winnerTeam,
    delta,
    overA,
    levelsBefore: [levelsBefore[0], levelsBefore[1]],
    levelsAfter,
    nextLevel: newLevel,
    nextLevelOwner: winnerTeam,
  };
}
