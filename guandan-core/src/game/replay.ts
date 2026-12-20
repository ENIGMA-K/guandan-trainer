// 复盘：DealRecord → 逐步重放帧 + 逐手建议（你 vs AI 建议）

import type { Card, RuleContext } from '../types';
import { beats } from '../rule';
import { applyDealAction } from './flow';
import { enumeratePlays } from './plays';
import { learnedAction } from './aiLearned';
import type { AiAction } from './ai';
import { aiViewOf } from './aiView';
import type { DealAction, DealRecord, DealState, Seat } from './types';

function ctxOf(level: number): RuleContext {
  return { level, variantId: 'official' };
}

/** 从记录还原「出牌开始前」的初始状态 */
export function dealStateFromRecord(rec: DealRecord): DealState {
  return {
    dealNo: rec.dealNo,
    level: rec.level,
    levelOwner: rec.levelOwner,
    openingHands: rec.hands,
    openingLeader: rec.leader,
    hands: rec.hands,
    turn: rec.leader,
    leader: rec.leader,
    lastPlay: null,
    passCount: 0,
    trickNo: 1,
    finished: [],
    ended: false,
    records: [],
    tribute: rec.tribute,
  };
}

export interface ReplayStep {
  readonly index: number;              // 0 = 开局；i+1 = 执行第 i 个动作之后
  readonly state: DealState;           // 该步之后的状态
  readonly action: DealAction | null;  // 到达该步的动作（0 为 null）
  readonly seat: Seat | null;
}

/** 重放整副：返回 len(actions)+1 个 step */
export function replaySteps(rec: DealRecord): ReplayStep[] {
  const ctx = ctxOf(rec.level);
  let state = dealStateFromRecord(rec);
  const steps: ReplayStep[] = [{ index: 0, state, action: null, seat: null }];
  for (let i = 0; i < rec.actions.length; i++) {
    const a = rec.actions[i];
    const action: DealAction = a.kind === 'play'
      ? { kind: 'play', cards: a.cards ?? [] }
      : { kind: 'pass' };
    state = applyDealAction(state, action, ctx);
    steps.push({ index: i + 1, state, action, seat: a.seat });
  }
  return steps;
}

export interface DecisionReview {
  readonly actionIndex: number;     // 在 rec.actions 中的下标
  readonly stepIndex: number;       // replaySteps 下标（= actionIndex + 1，即动作执行后）
  readonly trickNo: number;         // 动作发生时所在圈
  readonly mine: DealAction;
  readonly suggestion: AiAction;    // AI 建议（学习型 learnedAction）
  readonly matched: boolean;        // 你的选择是否与建议一致
  readonly legalPlays: number;      // 当时合法的出牌选项数（不含过牌）
}

function sameCards(a: readonly Card[], b: readonly Card[]): boolean {
  if (a.length !== b.length) return false;
  const ids = new Set(a.map((c) => c.id));
  return b.every((c) => ids.has(c.id));
}

/** 逐手评价：对 humanSeat（默认你=0）的每一步给出 AI 建议与一致性 */
export function reviewDecisions(rec: DealRecord, humanSeat: Seat = 0): DecisionReview[] {
  const ctx = ctxOf(rec.level);
  let state = dealStateFromRecord(rec);
  const out: DecisionReview[] = [];

  for (let i = 0; i < rec.actions.length; i++) {
    const a = rec.actions[i];
    const mine: DealAction = a.kind === 'play'
      ? { kind: 'play', cards: a.cards ?? [] }
      : { kind: 'pass' };

    if (a.seat === humanSeat) {
      const suggestion = learnedAction(aiViewOf(state, humanSeat), ctx);
      const options = enumeratePlays(state.hands[humanSeat], ctx);
      const legalPlays = state.lastPlay
        ? options.filter((o) => beats(o.desc, state.lastPlay!.desc, ctx)).length
        : options.length;
      const matched = mine.kind === suggestion.kind && (
        mine.kind === 'pass' ||
        (suggestion.kind === 'play' && sameCards(mine.cards, suggestion.cards))
      );
      out.push({
        actionIndex: i,
        stepIndex: i + 1,
        trickNo: state.trickNo,
        mine,
        suggestion,
        matched,
        legalPlays,
      });
    }
    state = applyDealAction(state, mine, ctx);
  }
  return out;
}
