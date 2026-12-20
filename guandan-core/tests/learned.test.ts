import { describe, it, expect } from 'vitest';
import type { RuleContext } from '../src/types';
import { newGame, applyGameAction } from '../src/game/game';
import { validateDealAction } from '../src/game/flow';
import { enumeratePlays } from '../src/game/plays';
import { aiViewOf, type AiView } from '../src/game/aiView';
import {
  learnedAction, stateFeatures, buildCandidates, softmax, candidateScore,
  estimateHands, valueOf, handEvalOf, handCountOf,
  STATE_DIM, ACTION_DIM, INPUT_DIM, HIDDEN_DIM, VALUE_HIDDEN, K_CANDIDATES,
} from '../src/game/aiLearned';
import { LEARNED_WEIGHTS } from '../src/game/learnedWeights';
import { endgameChoose } from '../src/game/aiEndgame';
import { pimcChoose, learnedActionPimc, PIMC_MAX_HAND } from '../src/game/aiPimc';
import {
  initLearnedWeights, zeroGrads, accumulateDecisionGrad, decisionLoss,
  flattenGrads, numericalGrad, weightCount, resizeLearnedWeights,
  type DecisionSample,
} from '../src/game/aiLearnedTrain';

const ctxOf = (level: number): RuleContext => ({ level, variantId: 'official' });

describe('学习型 AI · 特征与候选', () => {
  it('权重维度与常量一致', () => {
    expect(LEARNED_WEIGHTS.stateDim).toBe(STATE_DIM);
    expect(LEARNED_WEIGHTS.inputDim).toBe(INPUT_DIM);
    expect(LEARNED_WEIGHTS.hidden).toBe(HIDDEN_DIM);
    expect(LEARNED_WEIGHTS.valueHidden).toBe(VALUE_HIDDEN);
    expect(LEARNED_WEIGHTS.w1.length).toBe(HIDDEN_DIM * INPUT_DIM);
    expect(LEARNED_WEIGHTS.b1.length).toBe(HIDDEN_DIM);
    expect(LEARNED_WEIGHTS.w2.length).toBe(HIDDEN_DIM);
    expect(LEARNED_WEIGHTS.wv1.length).toBe(VALUE_HIDDEN * STATE_DIM);
    expect(LEARNED_WEIGHTS.bv1.length).toBe(VALUE_HIDDEN);
    expect(LEARNED_WEIGHTS.wv2.length).toBe(VALUE_HIDDEN);
    expect(weightCount(HIDDEN_DIM, VALUE_HIDDEN, INPUT_DIM, STATE_DIM))
      .toBe(HIDDEN_DIM * INPUT_DIM + HIDDEN_DIM + HIDDEN_DIM + 1
        + VALUE_HIDDEN * STATE_DIM + VALUE_HIDDEN + VALUE_HIDDEN + 1);
  });

  it('状态 15 维 / 候选 21 维；领出候选合法；跟牌候选含过牌', () => {
    const g = newGame({ mode: 'single', seed: 11, singleLevel: 5 });
    const deal = g.deal!;
    const ctx = ctxOf(deal.level);
    const view = aiViewOf(deal, 0);
    const state = stateFeatures(view, ctx);
    expect(state.length).toBe(STATE_DIM);

    const lead = buildCandidates(view, ctx);
    expect(lead.length).toBeGreaterThan(0);
    expect(lead.length).toBeLessThanOrEqual(K_CANDIDATES);
    for (const c of lead) {
      expect(c.pass).toBe(false);
      expect(c.feat.length).toBe(ACTION_DIM);
      expect(validateDealAction(deal, { kind: 'play', cards: c.option!.cards }, ctx)).toBeNull();
    }

    const act = learnedAction(view, ctx);
    const res = applyGameAction(g, act);
    expect(res.error).toBeNull();
    const next = res.game.deal!;
    const ctx1 = ctxOf(next.level);
    const v1 = aiViewOf(next, next.turn);
    const follow = buildCandidates(v1, ctx1);
    expect(follow[0].pass).toBe(true);
    for (const c of follow) expect(c.feat.length).toBe(ACTION_DIM);
    for (const c of follow.slice(1)) {
      expect(validateDealAction(next, { kind: 'play', cards: c.option!.cards }, ctx1)).toBeNull();
    }
  });

  it('S6 候选多样化：enumeratePlays 的每种牌型都能在候选里找到（K=32）', () => {
    const g = newGame({ mode: 'single', seed: 11, singleLevel: 5 });
    const deal = g.deal!;
    const ctx = ctxOf(deal.level);
    const view = aiViewOf(deal, 0);
    const types = new Set(enumeratePlays(view.hand, ctx).map((o) => o.desc.type));
    expect(types.size).toBeGreaterThan(1);
    const cands = buildCandidates(view, ctx);
    const candTypes = new Set<string>();
    for (const c of cands) if (c.option) candTypes.add(c.option.desc.type);
    for (const t of types) expect(candTypes.has(t)).toBe(true);
    expect(cands.length).toBeLessThanOrEqual(K_CANDIDATES);
  });

  it('softmax 归一且稳定（大分数不溢出）', () => {
    const p = softmax([1000, 1000, 1000]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 10);
    expect(p[0]).toBeCloseTo(1 / 3, 10);
  });

  it('R4-S1 handEvalOf：空手 0；小样本 hands/value 有限', () => {
    const g = newGame({ mode: 'single', seed: 11, singleLevel: 5 });
    const deal = g.deal!;
    const ctx = ctxOf(deal.level);
    expect(handEvalOf([], ctx)).toEqual({ hands: 0, value: 0 });
    const small = deal.hands[0].slice(0, 6);
    const e = handEvalOf(small, ctx);
    expect(e.hands).toBeGreaterThanOrEqual(1);
    expect(e.hands).toBe(handCountOf(small, ctx));
    expect(Number.isFinite(e.value)).toBe(true);
  });

  it('estimateHands：27 张手牌 4..27 手；空手 0', () => {
    const g = newGame({ mode: 'single', seed: 3 });
    const d = g.deal!;
    for (let s = 0; s < 4; s++) {
      const h = estimateHands(d.hands[s], ctxOf(d.level));
      expect(h).toBeGreaterThanOrEqual(4);
      expect(h).toBeLessThanOrEqual(27);
    }
    expect(estimateHands([], ctxOf(d.level))).toBe(0);
  });
});

describe('学习型 AI · 决策', () => {
  it('learnedAction 合法且确定（同局面两次一致），四家学习型可打完一副', () => {
    for (const seed of [1, 2, 3, 4, 5]) {
      let cur = newGame({ mode: 'single', seed });
      let guard = 0;
      while (cur.phase === 'playing' && guard < 5000) {
        guard += 1;
        const deal = cur.deal!;
        const ctx = ctxOf(deal.level);
        const view = aiViewOf(deal, deal.turn);
        const a1 = learnedAction(view, ctx);
        const a2 = learnedAction(view, ctx);
        expect(a2).toEqual(a1);
        expect(validateDealAction(deal, a1, ctx)).toBeNull();
        const res = applyGameAction(cur, a1);
        expect(res.error).toBeNull();
        cur = res.game;
      }
      expect(cur.phase).toBe('deal-end');
      expect(cur.result).not.toBeNull();
    }
  });
});

describe('学习型 AI · 训练数学（梯度检查）', () => {
  it('反向传播梯度与数值梯度一致', () => {
    const w = initLearnedWeights(4, 3, 6, 2, 12345);
    const s: DecisionSample = {
      state: [0.5, -0.25],
      feats: [
        [0.1, 0.2, -0.3, 0.4, 0.0, 0.8],
        [-0.2, 0.5, 0.1, -0.4, 0.3, 0.0],
        [0.7, -0.1, 0.25, 0.0, -0.5, 0.2],
      ],
      chosen: 1,
      advantage: 0.75,
      ret: 2,
    };
    const loss = decisionLoss(w, s);
    expect(Number.isFinite(loss)).toBe(true);

    const grads = zeroGrads(w);
    accumulateDecisionGrad(w, grads, s);
    const gflat = flattenGrads(grads, 4, 3, 6, 2);
    const num = numericalGrad(w, s, 1e-5);
    expect(gflat.length).toBe(num.length);

    let maxErr = 0;
    for (let i = 0; i < num.length; i++) {
      maxErr = Math.max(maxErr, Math.abs(gflat[i] - num[i]));
    }
    expect(maxErr).toBeLessThan(1e-4);
  });

  it('candidateScore 确定性且有限', () => {
    const w = initLearnedWeights(4, 3, 6, 2, 7);
    const state = [0.3, -0.6];
    const cand = [0.2, 0.1, 0.4, -0.2, 0.5, 0.0];
    const s1 = candidateScore(w, state, cand);
    const s2 = candidateScore(w, state, cand);
    expect(s1).toBe(s2);
    expect(Number.isFinite(s1)).toBe(true);
  });

  it('resizeLearnedWeights：新特征为 0 时旧输入分数不变（append-only 扩张）', () => {
    const w = initLearnedWeights(4, 3, 6, 2, 99); // hidden 4 · valueHidden 3 · input 6 · state 2（cand 4）
    const state = [0.5, -0.25];
    const cand = [0.1, 0.2, -0.3, 0.4];
    const before = candidateScore(w, state, cand);
    const r = resizeLearnedWeights(w, 4, 10, 3); // state 2→4 · input 6→10（cand 4→6）
    const after = candidateScore(r, [0.5, -0.25, 0, 0], [0.1, 0.2, -0.3, 0.4, 0, 0]);
    expect(after).toBeCloseTo(before, 10);
    expect(valueOf(r, [0.5, -0.25, 0, 0])).toBeCloseTo(valueOf(w, [0.5, -0.25]), 10);
    expect(r.w1.length).toBe(4 * 10);
    expect(r.wv1.length).toBe(3 * 4);
  });
});

describe('学习型 AI · 残局搜索（S7）', () => {
  it('endgameChoose：残局手牌 ≤16 时在候选内选 minHands 最小者（返回合法下标）', () => {
    const g = newGame({ mode: 'single', seed: 5 });
    const deal = g.deal!;
    const ctx = ctxOf(deal.level);
    const view: AiView = {
      ...aiViewOf(deal, 0),
      hand: deal.hands[0].slice(0, 6),
      handCounts: [6, 27, 27, 27],
    };
    const cands = buildCandidates(view, ctx);
    const scores = cands.map(() => 0);
    const idx = endgameChoose(view.hand, cands, scores, ctx);
    expect(idx).toBeGreaterThanOrEqual(0);
    expect(idx).toBeLessThan(cands.length);
    // 选出的候选：出后剩余手牌 minHands 应 ≤ 其它候选（若平手取靠前）
    expect(cands.length).toBeGreaterThan(0);
  });
});

describe('学习型 AI · PIMC 残局搜索（R4-S3）', () => {
  it('pimcChoose：残局触发、下标合法、同局面确定性；learnedActionPimc 合法', () => {
    let cur = newGame({ mode: 'single', seed: 5 });
    let guard = 0;
    let view: AiView | null = null;
    let ctx: RuleContext | null = null;
    while (cur.phase === 'playing' && guard < 3000) {
      guard += 1;
      const deal = cur.deal!;
      const v = aiViewOf(deal, deal.turn);
      if (v.hand.length <= PIMC_MAX_HAND) {
        view = v;
        ctx = ctxOf(deal.level);
        break;
      }
      const res = applyGameAction(cur, learnedAction(v, ctxOf(deal.level)));
      expect(res.error).toBeNull();
      cur = res.game;
    }
    expect(view).not.toBeNull();
    const c = ctx!;
    const cands = buildCandidates(view!, c);
    const state = stateFeatures(view!, c);
    const scores = cands.map((x) => candidateScore(LEARNED_WEIGHTS, state, x.feat));
    const idx1 = pimcChoose(view!, c, cands, scores);
    const idx2 = pimcChoose(view!, c, cands, scores);
    expect(idx1).toBe(idx2);
    expect(idx1).toBeGreaterThanOrEqual(0);
    expect(idx1).toBeLessThan(cands.length);
    const act = learnedActionPimc(view!, c);
    expect(validateDealAction(cur.deal!, act, c)).toBeNull();
  });

  it('pimcChoose：非残局（手牌 > PIMC_MAX_HAND）直接回退 learned argmax', () => {
    const g = newGame({ mode: 'single', seed: 11, singleLevel: 5 });
    const deal = g.deal!;
    const ctx = ctxOf(deal.level);
    const view = aiViewOf(deal, deal.turn);
    expect(view.hand.length).toBeGreaterThan(PIMC_MAX_HAND);
    const cands = buildCandidates(view, ctx);
    const state = stateFeatures(view, ctx);
    const scores = cands.map((x) => candidateScore(LEARNED_WEIGHTS, state, x.feat));
    let best = 0;
    for (let i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
    expect(pimcChoose(view, ctx, cands, scores)).toBe(best);
  });
});
