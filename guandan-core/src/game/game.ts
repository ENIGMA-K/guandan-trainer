// 整局编排：发牌 → 进贡 → 出牌 → 结算 → 下一副 → 过 A 结束
// 所有函数返回新 GameState（不可变）

import type { Card, RuleContext } from '../types';
import { dealHands } from './deal';
import { mulberry32, mixSeed } from './rng';
import { applyDealAction, validateDealAction } from './flow';
import {
  applyGifts, applyReturn, autoReturnCard, allowedReturnCards, planTribute,
} from './tribute';
import { computeDealResult } from './level';
import { suggestAction } from './ai';
import { learnedAction } from './aiLearned';
import { aiViewOf } from './aiView';
import type {
  AiPolicy, DealAction, DealRecord, DealResult, DealState, GameMode, GameState,
  Seat, TeamId, TributeRecord, TributeReturn, TributeState,
} from './types';

function ctxOf(level: number): RuleContext {
  return { level, variantId: 'official' };
}

export interface NewGameOptions {
  readonly mode: GameMode;
  readonly seed?: number;
  readonly singleLevel?: number;
}

function buildDeal(
  dealNo: number,
  level: number,
  levelOwner: TeamId,
  hands: readonly (readonly Card[])[],
  leader: Seat,
  tribute: TributeRecord | null,
): DealState {
  return {
    dealNo,
    level,
    levelOwner,
    openingHands: hands,
    openingLeader: leader,
    hands,
    turn: leader,
    leader,
    lastPlay: null,
    passCount: 0,
    trickNo: 1,
    finished: [],
    ended: false,
    records: [],
    tribute,
  };
}

export function newGame(opts: NewGameOptions): GameState {
  const seed = (opts.seed ?? ((Date.now() ^ Math.floor(Math.random() * 0x7fffffff)) >>> 0)) >>> 0;

  if (opts.mode === 'single') {
    const level = opts.singleLevel ?? (2 + Math.floor(mulberry32(mixSeed(seed, 7))() * 13));
    const base: GameState = {
      mode: 'single', seed, levels: [level, level], levelOwner: 0, dealNo: 1,
      singleLevel: level, phase: 'playing', deal: null, tribute: null, result: null,
      winner: null, records: [],
    };
    return beginDeal(base, null);
  }

  const base: GameState = {
    mode: 'full', seed, levels: [2, 2], levelOwner: 0, dealNo: 1,
    singleLevel: null, phase: 'playing', deal: null, tribute: null, result: null,
    winner: null, records: [],
  };
  return beginDeal(base, null);
}

/** 开始当前 dealNo 的一副：发牌 + （完整一局第 2 副起）进贡 */
function beginDeal(state: GameState, prevResult: DealResult | null): GameState {
  const level = state.mode === 'single' ? (state.singleLevel ?? 2) : state.levels[state.levelOwner];
  const ctx = ctxOf(level);
  const fresh = dealHands(state.seed, state.dealNo);

  const needsTribute = state.mode === 'full' && state.dealNo > 1 && prevResult !== null;
  if (!needsTribute) {
    const deal = buildDeal(state.dealNo, level, state.levelOwner, fresh, 0, null);
    return { ...state, phase: 'playing', deal, tribute: null, result: null };
  }

  const plan = planTribute(prevResult!.order, fresh, ctx);
  if (plan.kind === 'anti') {
    const record: TributeRecord = { kind: 'anti', gifts: [], returns: [], leaderAfter: plan.leaderAfter };
    const deal = buildDeal(state.dealNo, level, state.levelOwner, fresh, plan.leaderAfter, record);
    return { ...state, phase: 'playing', deal, tribute: null, result: null };
  }

  const offered = applyGifts(fresh, plan.gifts);
  const tribute: TributeState = {
    record: { kind: plan.kind, gifts: plan.gifts, returns: [], leaderAfter: plan.leaderAfter },
    pendingReturns: plan.returnSteps,
    hands: offered,
    dealNo: state.dealNo,
    level,
    levelOwner: state.levelOwner,
  };
  return resolveReturns({ ...state, phase: 'playing', tribute: null, deal: null, result: null }, tribute, ctx);
}

function applyReturnStep(t: TributeState, card: Card): TributeState {
  const step = t.pendingReturns[0];
  const ret: TributeReturn = { from: step.from, to: step.to, card };
  return {
    ...t,
    hands: applyReturn(t.hands, ret),
    record: { ...t.record, returns: [...t.record.returns, ret] },
    pendingReturns: t.pendingReturns.slice(1),
  };
}

/** 依次处理还贡：座位 0 是人类 → 停下等选择；其余自动还 */
function resolveReturns(state: GameState, start: TributeState, ctx: RuleContext): GameState {
  let t = start;
  while (t.pendingReturns.length > 0) {
    const step = t.pendingReturns[0];
    if (step.from === 0) {
      return { ...state, phase: 'tribute', tribute: t, deal: null, result: null };
    }
    t = applyReturnStep(t, autoReturnCard(t.hands[step.from], ctx));
  }
  const deal = buildDeal(t.dealNo, t.level, t.levelOwner, t.hands, t.record.leaderAfter, t.record);
  return { ...state, phase: 'playing', deal, tribute: null, result: null };
}

/** 还贡阶段：人类（座位 0）选一张牌还贡 */
export function submitReturn(game: GameState, cardId: string): { game: GameState; error: string | null } {
  if (game.phase !== 'tribute' || !game.tribute) return { game, error: '现在不在还贡阶段' };
  const t = game.tribute;
  const step = t.pendingReturns[0];
  if (!step || step.from !== 0) return { game, error: '现在不需要你还贡' };

  const ctx = ctxOf(t.level);
  const hand = t.hands[0];
  const card = hand.find((c) => c.id === cardId);
  if (!card) return { game, error: '这张牌不在你的手牌中' };
  const allowed = allowedReturnCards(hand, ctx);
  if (!allowed.some((c) => c.id === cardId)) {
    return { game, error: '只能还牌点 10（含）以下的牌；若手里均大于 10 只能还最小的牌' };
  }
  const next = applyReturnStep(t, card);
  return { game: resolveReturns(game, next, ctx), error: null };
}

/** 在出牌阶段执行当前行动座位的一手操作 */
export function applyGameAction(
  game: GameState,
  action: DealAction,
): { game: GameState; error: string | null } {
  if (game.phase !== 'playing' || !game.deal) return { game, error: '现在不在出牌阶段' };
  const deal = game.deal;
  const ctx = ctxOf(deal.level);
  const err = validateDealAction(deal, action, ctx);
  if (err) return { game, error: err };

  const nextDeal = applyDealAction(deal, action, ctx);
  if (!nextDeal.ended) return { game: { ...game, deal: nextDeal }, error: null };

  const result = computeDealResult(nextDeal, game.levels);
  const record: DealRecord = {
    dealNo: nextDeal.dealNo,
    level: nextDeal.level,
    levelOwner: nextDeal.levelOwner,
    hands: nextDeal.openingHands,
    leader: nextDeal.openingLeader,
    actions: nextDeal.records.map((r) =>
      r.kind === 'play'
        ? { seat: r.seat, kind: 'play' as const, cards: r.cards }
        : { seat: r.seat, kind: 'pass' as const },
    ),
    tribute: nextDeal.tribute,
    result,
  };
  const records = [...game.records, record];

  if (game.mode === 'full' && result.overA) {
    return {
      game: {
        ...game,
        deal: nextDeal,
        result,
        records,
        winner: result.winnerTeam,
        levels: result.levelsAfter,
        levelOwner: result.nextLevelOwner,
        phase: 'game-end',
      },
      error: null,
    };
  }

  return {
    game: {
      ...game,
      deal: nextDeal,
      result,
      records,
      levels: game.mode === 'full' ? result.levelsAfter : game.levels,
      levelOwner: game.mode === 'full' ? result.nextLevelOwner : game.levelOwner,
      phase: 'deal-end',
    },
    error: null,
  };
}

/** 完整一局：一副结算后开下一副（单副模式不适用，由 UI 重新 newGame） */
export function startNextDeal(game: GameState): GameState {
  if (game.phase !== 'deal-end' || game.mode !== 'full') return game;
  const carried: GameState = {
    ...game,
    dealNo: game.dealNo + 1,
    phase: 'playing',
    deal: null,
    tribute: null,
  };
  return beginDeal(carried, game.result);
}

/** AI 走一步（当前行动座位不是人类时）；policy 选择启发式或学习型策略，均只读 AiView */
export function aiAct(game: GameState, policy: AiPolicy = 'heuristic'): GameState {
  if (game.phase !== 'playing' || !game.deal) return game;
  const deal = game.deal;
  if (deal.turn === 0) return game;
  const ctx = ctxOf(deal.level);
  const view = aiViewOf(deal, deal.turn);
  const action = policy === 'learned' ? learnedAction(view, ctx) : suggestAction(view, ctx);
  const res = applyGameAction(game, action);
  if (res.error) {
    // 兜底：能过牌就过，否则说明状态有问题
    if (deal.lastPlay) return applyGameAction(game, { kind: 'pass' }).game;
    throw new Error(`AI 出牌失败: ${res.error}`);
  }
  return res.game;
}
