// 学习型 AI 的训练侧数学：初始化 / 前向缓存 / 反向传播 / Adam / 损失 / 数值梯度检查
// 只用于训练脚本（scripts/train-learned.ts）与梯度检查测试；浏览器端只跑 aiLearned.ts 的前向推断

import type { LearnedWeights } from './aiLearned';
import { candidateScore, softmax, valueOf } from './aiLearned';
import { mulberry32 } from './rng';

/** 价值头 MSE 项的权重 λ */
export const VALUE_LOSS_WEIGHT = 0.5;

export function initLearnedWeights(
  hidden: number,
  inputDim: number,
  stateDim: number,
  seed: number,
): LearnedWeights {
  const rnd = mulberry32(seed);
  const limit1 = Math.sqrt(6 / (inputDim + hidden));
  const limit2 = Math.sqrt(6 / (hidden + 1)) * 0.2; // 输出层小初始化 → 早期策略接近均匀（探索）
  const w1 = new Array<number>(hidden * inputDim);
  for (let i = 0; i < w1.length; i++) w1[i] = (rnd() * 2 - 1) * limit1;
  const w2 = new Array<number>(hidden);
  for (let j = 0; j < hidden; j++) w2[j] = (rnd() * 2 - 1) * limit2;
  return {
    hidden,
    inputDim,
    stateDim,
    w1,
    b1: new Array<number>(hidden).fill(0),
    w2,
    b2: 0,
    wv: new Array<number>(stateDim).fill(0),
    bv: 0,
  };
}

export interface LearnedGrads {
  w1: number[];
  b1: number[];
  w2: number[];
  b2: number;
  wv: number[];
  bv: number;
}

export function zeroGrads(w: LearnedWeights): LearnedGrads {
  return {
    w1: new Array<number>(w.hidden * w.inputDim).fill(0),
    b1: new Array<number>(w.hidden).fill(0),
    w2: new Array<number>(w.hidden).fill(0),
    b2: 0,
    wv: new Array<number>(w.stateDim).fill(0),
    bv: 0,
  };
}

export interface DecisionSample {
  readonly state: readonly number[];
  readonly feats: readonly (readonly number[])[];
  readonly chosen: number;
  readonly advantage: number; // ret − V(state)
  readonly ret: number;       // 本副队伍结果（±delta）
}

/**
 * 损失函数：L = −adv·log π(chosen) + λ·0.5·(V(s) − ret)²
 * （REINFORCE + 价值 baseline；λ = VALUE_LOSS_WEIGHT）
 */
export function decisionLoss(w: LearnedWeights, s: DecisionSample): number {
  const z = s.feats.map((f) => candidateScore(w, s.state, f));
  const p = softmax(z);
  const logp = Math.log(Math.max(p[s.chosen], 1e-12));
  const v = valueOf(w, s.state);
  return -s.advantage * logp + VALUE_LOSS_WEIGHT * 0.5 * (v - s.ret) ** 2;
}

/**
 * 策略部分梯度：L = −advantage·log π(chosen)
 * - REINFORCE：advantage = ret − V(state)
 * - 行为克隆（BC）：advantage = 1（即交叉熵 −log π(target)）
 * 前向缓存 → 手写反向传播。
 */
export function accumulatePolicyGrad(
  w: LearnedWeights,
  g: LearnedGrads,
  state: readonly number[],
  feats: readonly (readonly number[])[],
  chosen: number,
  advantage: number,
): void {
  const H = w.hidden;
  const D = w.inputDim;
  const S = w.stateDim;
  const n = feats.length;

  const xs: number[][] = new Array(n);
  const hs: number[][] = new Array(n);
  const z = new Array<number>(n);

  for (let k = 0; k < n; k++) {
    const x = new Array<number>(D);
    for (let i = 0; i < S; i++) x[i] = state[i];
    const f = feats[k];
    for (let i = S; i < D; i++) x[i] = f[i - S];
    const h = new Array<number>(H);
    for (let j = 0; j < H; j++) {
      const row = j * D;
      let acc = w.b1[j];
      for (let i = 0; i < D; i++) acc += w.w1[row + i] * x[i];
      h[j] = Math.tanh(acc);
    }
    let zk = w.b2;
    for (let j = 0; j < H; j++) zk += w.w2[j] * h[j];
    xs[k] = x;
    hs[k] = h;
    z[k] = zk;
  }

  const p = softmax(z);

  // ∂L/∂z_k = adv·(p_k − 1[k = chosen])
  for (let k = 0; k < n; k++) {
    const dk = advantage * (p[k] - (k === chosen ? 1 : 0));
    if (dk === 0) continue;
    g.b2 += dk;
    const h = hs[k];
    const x = xs[k];
    for (let j = 0; j < H; j++) {
      g.w2[j] += dk * h[j];
      const gj = dk * w.w2[j] * (1 - h[j] * h[j]); // tanh' = 1 − h²
      if (gj === 0) continue;
      g.b1[j] += gj;
      const row = j * D;
      for (let i = 0; i < D; i++) g.w1[row + i] += gj * x[i];
    }
  }
}

/** 价值头梯度：L_v = λ·0.5·(V(s) − ret)² */
export function accumulateValueGrad(
  w: LearnedWeights,
  g: LearnedGrads,
  state: readonly number[],
  ret: number,
): void {
  const v = valueOf(w, state);
  const dv = VALUE_LOSS_WEIGHT * (v - ret);
  g.bv += dv;
  for (let i = 0; i < w.stateDim; i++) g.wv[i] += dv * state[i];
}

/** 把一次决策的损失梯度累加进 g（策略 + 价值 = REINFORCE with baseline） */
export function accumulateDecisionGrad(
  w: LearnedWeights,
  g: LearnedGrads,
  s: DecisionSample,
): void {
  accumulatePolicyGrad(w, g, s.state, s.feats, s.chosen, s.advantage);
  accumulateValueGrad(w, g, s.state, s.ret);
}

// ── 扁平化（Adam 用） ─────────────────────────────────────

export function weightCount(hidden: number, inputDim: number, stateDim: number): number {
  return hidden * inputDim + hidden + hidden + 1 + stateDim + 1;
}

export function flattenWeights(w: LearnedWeights): Float64Array {
  const out = new Float64Array(weightCount(w.hidden, w.inputDim, w.stateDim));
  let o = 0;
  for (let i = 0; i < w.w1.length; i++) out[o++] = w.w1[i];
  for (let i = 0; i < w.b1.length; i++) out[o++] = w.b1[i];
  for (let i = 0; i < w.w2.length; i++) out[o++] = w.w2[i];
  out[o++] = w.b2;
  for (let i = 0; i < w.wv.length; i++) out[o++] = w.wv[i];
  out[o++] = w.bv;
  return out;
}

export function flattenGrads(
  g: LearnedGrads,
  hidden: number,
  inputDim: number,
  stateDim: number,
): Float64Array {
  const out = new Float64Array(weightCount(hidden, inputDim, stateDim));
  let o = 0;
  for (let i = 0; i < g.w1.length; i++) out[o++] = g.w1[i];
  for (let i = 0; i < g.b1.length; i++) out[o++] = g.b1[i];
  for (let i = 0; i < g.w2.length; i++) out[o++] = g.w2[i];
  out[o++] = g.b2;
  for (let i = 0; i < g.wv.length; i++) out[o++] = g.wv[i];
  out[o++] = g.bv;
  return out;
}

export function unflattenWeights(
  flat: ArrayLike<number>,
  hidden: number,
  inputDim: number,
  stateDim: number,
): LearnedWeights {
  let o = 0;
  const w1 = new Array<number>(hidden * inputDim);
  for (let i = 0; i < w1.length; i++) w1[i] = flat[o++];
  const b1 = new Array<number>(hidden);
  for (let i = 0; i < b1.length; i++) b1[i] = flat[o++];
  const w2 = new Array<number>(hidden);
  for (let i = 0; i < w2.length; i++) w2[i] = flat[o++];
  const b2 = flat[o++];
  const wv = new Array<number>(stateDim);
  for (let i = 0; i < wv.length; i++) wv[i] = flat[o++];
  const bv = flat[o++];
  return { hidden, inputDim, stateDim, w1, b1, w2, b2, wv, bv };
}

/** Adam 优化器（对扁平参数向量原地更新） */
export class Adam {
  private readonly lr: number;
  private readonly beta1: number;
  private readonly beta2: number;
  private readonly eps: number;
  private readonly m: Float64Array;
  private readonly v: Float64Array;
  private t = 0;

  constructor(lr: number, dim: number, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
    this.lr = lr;
    this.beta1 = beta1;
    this.beta2 = beta2;
    this.eps = eps;
    this.m = new Float64Array(dim);
    this.v = new Float64Array(dim);
  }

  step(params: Float64Array, grad: Float64Array): void {
    this.t += 1;
    const b1 = this.beta1;
    const b2 = this.beta2;
    const bc1 = 1 - Math.pow(b1, this.t);
    const bc2 = 1 - Math.pow(b2, this.t);
    for (let i = 0; i < params.length; i++) {
      const gi = grad[i];
      this.m[i] = b1 * this.m[i] + (1 - b1) * gi;
      this.v[i] = b2 * this.v[i] + (1 - b2) * gi * gi;
      const mh = this.m[i] / bc1;
      const vh = this.v[i] / bc2;
      params[i] -= (this.lr * mh) / (Math.sqrt(vh) + this.eps);
    }
  }
}

/** 中心差分数值梯度（梯度检查测试用） */
export function numericalGrad(w: LearnedWeights, s: DecisionSample, eps = 1e-5): Float64Array {
  const flat = flattenWeights(w);
  const out = new Float64Array(flat.length);
  for (let i = 0; i < flat.length; i++) {
    const orig = flat[i];
    flat[i] = orig + eps;
    const lp = decisionLoss(unflattenWeights(flat, w.hidden, w.inputDim, w.stateDim), s);
    flat[i] = orig - eps;
    const lm = decisionLoss(unflattenWeights(flat, w.hidden, w.inputDim, w.stateDim), s);
    flat[i] = orig;
    out[i] = (lp - lm) / (2 * eps);
  }
  return out;
}
