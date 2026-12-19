// 学习型 AI（DanKS 式·轻量）自博弈训练：REINFORCE 或 PPO+GAE + 线性价值 baseline，Adam 更新
//
// 用法：npm run ai:train -- [--deals 3000] [--batch 32] [--lr 0.003] [--seed 1]
//                            [--hidden 64] [--out src/game/learnedWeights.ts]
//                            [--init random|current] [--bc-deals 200] [--bc-epochs 3] [--bc-batch 4]
//                            [--algo reinforce|ppo] [--epochs 3] [--clip 0.2] [--lambda 0.95]
//                            [--opp-heuristic 0..1]
//
// 环境：newGame({ mode:'single', seed }) 随级牌单副（无进贡），applyGameAction 走到底。
// 自博弈：四家共用同一网络，每步按 softmax 采样候选；整副奖励 r = 本队头游 ? +delta : −delta。
// 训练：REINFORCE：损失 = −adv·log π(chosen) + 0.5·(V(s) − r)²；
//       PPO：按座位时间序 GAE(λ)，clip 目标多 epoch，价值 MSE 到 GAE return。
//       mini-batch 累梯度 →（全局范数裁剪）→ Adam。
// 对手池：--opp-heuristic p —— p 比例副里席位 1,3 用启发式（suggestAction），只对 0,2 记梯度。

import { readdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { Card, RuleContext } from '../src/types';
import { newGame, applyGameAction } from '../src/game/game';
import { aiViewOf, type AiView } from '../src/game/aiView';
import { suggestAction, type AiAction } from '../src/game/ai';
import {
  buildCandidates, stateFeatures, softmax, candidateScore, valueOf,
  STATE_DIM, INPUT_DIM, HIDDEN_DIM, VALUE_HIDDEN,
  type LearnedCandidate, type LearnedPolicy, type LearnedWeights,
} from '../src/game/aiLearned';
import {
  initLearnedWeights, zeroGrads, accumulateDecisionGrad, accumulatePolicyGrad,
  accumulateValueGrad, flattenWeights, flattenGrads, unflattenWeights, Adam, weightCount,
  resizeLearnedWeights,
  type DecisionSample,
} from '../src/game/aiLearnedTrain';
import { mulberry32, mixSeed } from '../src/game/rng';
import { teamOf, type DealAction, type Seat, type TeamId } from '../src/game/types';
import { LEARNED_WEIGHTS } from '../src/game/learnedWeights';
import { loadPolicyJson } from './weights-json';

function argNum(name: string, def: number): number {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0 || i + 1 >= process.argv.length) return def;
  const v = Number(process.argv[i + 1]);
  return Number.isFinite(v) ? v : def;
}

function argStr(name: string, def: string): string {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0 || i + 1 >= process.argv.length) return def;
  return process.argv[i + 1];
}

/** 布尔开关：--flag 出现且下一项不是 0/false 则为 true（默认 def） */
function argFlag(name: string, def: boolean): boolean {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return def;
  const next = process.argv[i + 1];
  return !(next === '0' || next === 'false');
}

/** cosine 学习率：base → 5% base（progress 0..1） */
function cosineLr(base: number, progress: number): number {
  const p = Math.min(1, Math.max(0, progress));
  return base * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * p)));
}

interface EpisodeDecision {
  readonly seat: Seat;
  readonly state: number[];
  readonly feats: number[][];
  readonly chosen: number;
}

interface Episode {
  readonly decisions: EpisodeDecision[];
  readonly winnerTeam: TeamId;
  readonly delta: number;
  readonly snapIdx: number; // R3-S8：本副 snapshot 对手下标（-1 = 非 snapshot）
}

function sampleIndex(p: readonly number[], rnd: () => number): number {
  let x = rnd();
  for (let i = 0; i < p.length; i++) {
    x -= p[i];
    if (x <= 0) return i;
  }
  return p.length - 1;
}

// ── R3-S8：联赛（对手池 / PFSP / 课程） ─────────────────────

interface LeagueEntry {
  readonly name: string;
  readonly policy: LearnedPolicy;
  emaWin: number; // PFSP 的 EMA 胜率（学习队 0,2 视角）
}

interface LeagueCfg {
  readonly pool: LeagueEntry[];
  readonly oppHeuristic: number; // heuristic 对手概率
  readonly leagueFrac: number;   // snapshot 对手概率
  readonly curriculum: boolean;  // 前 30% 副线性过渡
  readonly deals: number;        // 本次总副数（课程进度用）
}

interface OppInfo {
  readonly kind: 'self' | 'heuristic' | 'snapshot';
  readonly snapIdx: number; // -1 = 非 snapshot
}

const PFSP_ALPHA = 0.05;
const CURRICULUM_FRAC = 0.3;

/** PFSP 采样：概率 ∝ (1 − emaWin)² + 0.05 */
function pickPfsp(pool: readonly LeagueEntry[], rnd: () => number): number {
  const weights = pool.map((e) => (1 - e.emaWin) ** 2 + 0.05);
  let total = 0;
  for (const w of weights) total += w;
  let x = rnd() * total;
  for (let i = 0; i < pool.length; i++) {
    x -= weights[i];
    if (x <= 0) return i;
  }
  return pool.length - 1;
}

/** 对手类型概率：--curriculum 1 时前 30% 副 0.5→oppH / 0.1→leagueFrac 线性过渡，之后固定 */
function oppProb(done: number, cfg: LeagueCfg): { pHeur: number; pSnap: number } {
  const baseH = cfg.oppHeuristic;
  const baseS = cfg.leagueFrac;
  if (!cfg.curriculum) return { pHeur: baseH, pSnap: baseS };
  const u = done / Math.max(1, cfg.deals);
  if (u >= CURRICULUM_FRAC) return { pHeur: baseH, pSnap: baseS };
  const t = u / CURRICULUM_FRAC;
  return {
    pHeur: 0.5 + (baseH - 0.5) * t,
    pSnap: 0.1 + (baseS - 0.1) * t,
  };
}

/** 每副先按种子抽对手类型：heuristic（席位1,3启发式）· snapshot（池中快照，PFSP 采样）· self（四家同权重）；池空回退 self */
function drawOpponent(rnd: () => number, done: number, cfg: LeagueCfg): OppInfo {
  const { pHeur, pSnap } = oppProb(done, cfg);
  const pSnapshot = cfg.pool.length > 0 ? pSnap : 0;
  const roll = rnd();
  if (roll < pHeur) return { kind: 'heuristic', snapIdx: -1 };
  if (roll < pHeur + pSnapshot) return { kind: 'snapshot', snapIdx: pickPfsp(cfg.pool, rnd) };
  return { kind: 'self', snapIdx: -1 };
}

/** 快照对手的一步：用快照权重对候选 softmax 采样（不记梯度） */
function snapshotAction(
  view: AiView,
  ctx: RuleContext,
  pol: LearnedPolicy,
  rnd: () => number,
): DealAction {
  const state = stateFeatures(view, ctx);
  const cands = buildCandidates(view, ctx);
  let chosen = 0;
  if (cands.length > 1) {
    const z = cands.map((c) => candidateScore(pol, state, c.feat));
    chosen = sampleIndex(softmax(z), rnd);
  }
  const c = cands[chosen];
  return c.pass || !c.option ? { kind: 'pass' } : { kind: 'play', cards: c.option.cards };
}

/** PFSP：快照 EMA 胜率更新（学习队 0,2 视角；α=0.05） */
function updatePfsp(pool: LeagueEntry[], snapIdx: number, winnerTeam: TeamId): void {
  if (snapIdx < 0) return;
  const e = pool[snapIdx];
  const win = winnerTeam === 0 ? 1 : 0;
  e.emaWin += PFSP_ALPHA * (win - e.emaWin);
}

/** 当前权重 → 纯策略字段（每 N 副快照入池用） */
function policyOf(w: LearnedWeights): LearnedPolicy {
  return {
    hidden: w.hidden,
    inputDim: w.inputDim,
    stateDim: w.stateDim,
    w1: w.w1.slice(),
    b1: w.b1.slice(),
    w2: w.w2.slice(),
    b2: w.b2,
  };
}

/** 打一副（单副模式），四家按当前网络 softmax 采样，记录所有决策；R3-S8 联赛对手类型见 drawOpponent */
function sampleEpisode(w: LearnedWeights, seed: number, done: number, cfg: LeagueCfg): Episode {
  let g = newGame({ mode: 'single', seed });
  const decisions: EpisodeDecision[] = [];
  const rnd = mulberry32(mixSeed(seed, 0x51ed));
  const opp = drawOpponent(rnd, done, cfg); // heuristic / snapshot / self
  let guard = 0;
  while (g.phase === 'playing' && guard < 50000) {
    guard += 1;
    const deal = g.deal!;
    const seat = deal.turn;
    const ctx: RuleContext = { level: deal.level, variantId: 'official' };
    const view = aiViewOf(deal, seat);

    if (opp.kind !== 'self' && (seat === 1 || seat === 3)) {
      const act = opp.kind === 'heuristic'
        ? suggestAction(view, ctx)
        : snapshotAction(view, ctx, cfg.pool[opp.snapIdx].policy, rnd);
      const res = applyGameAction(g, act);
      if (res.error) throw new Error(`训练模拟出错: ${res.error}`);
      g = res.game;
      continue;
    }

    const state = stateFeatures(view, ctx);
    const cands = buildCandidates(view, ctx);
    let chosen = 0;
    if (cands.length > 1) {
      const z = cands.map((c) => candidateScore(w, state, c.feat));
      chosen = sampleIndex(softmax(z), rnd);
    }
    decisions.push({
      seat,
      state,
      feats: cands.map((c) => c.feat.slice()),
      chosen,
    });
    const c = cands[chosen];
    const action: DealAction = c.pass || !c.option
      ? { kind: 'pass' }
      : { kind: 'play', cards: c.option.cards };
    const res = applyGameAction(g, action);
    if (res.error) throw new Error(`训练模拟出错: ${res.error}`);
    g = res.game;
  }
  if (g.phase !== 'deal-end' || !g.result) throw new Error('单副模拟未正常结束');
  return { decisions, winnerTeam: g.result.winnerTeam, delta: g.result.delta, snapIdx: opp.snapIdx };
}

// ── PPO + GAE（--algo ppo） ────────────────────────────────

interface PpoDecision extends EpisodeDecision {
  readonly logProb: number; // 采样时 log π_old(a|s)
}

interface PpoEpisode {
  readonly decisions: PpoDecision[];
  readonly winnerTeam: TeamId;
  readonly delta: number;
  readonly snapIdx: number; // R3-S8：本副 snapshot 对手下标（-1 = 非 snapshot）
}

function logProbOf(
  w: LearnedWeights, state: readonly number[], feats: readonly (readonly number[])[], chosen: number,
): number {
  const z = feats.map((f) => candidateScore(w, state, f));
  const p = softmax(z);
  return Math.log(Math.max(p[chosen], 1e-12));
}

/** PPO 采样：同 sampleEpisode，另记 log π_old 供 ratio 用 */
function sampleEpisodePpo(w: LearnedWeights, seed: number, done: number, cfg: LeagueCfg): PpoEpisode {
  let g = newGame({ mode: 'single', seed });
  const decisions: PpoDecision[] = [];
  const rnd = mulberry32(mixSeed(seed, 0x51ed));
  const opp = drawOpponent(rnd, done, cfg); // heuristic / snapshot / self
  let guard = 0;
  while (g.phase === 'playing' && guard < 50000) {
    guard += 1;
    const deal = g.deal!;
    const seat = deal.turn;
    const ctx: RuleContext = { level: deal.level, variantId: 'official' };
    const view = aiViewOf(deal, seat);

    if (opp.kind !== 'self' && (seat === 1 || seat === 3)) {
      const act = opp.kind === 'heuristic'
        ? suggestAction(view, ctx)
        : snapshotAction(view, ctx, cfg.pool[opp.snapIdx].policy, rnd);
      const res = applyGameAction(g, act);
      if (res.error) throw new Error(`训练模拟出错: ${res.error}`);
      g = res.game;
      continue;
    }

    const state = stateFeatures(view, ctx);
    const cands = buildCandidates(view, ctx);
    const feats = cands.map((c) => c.feat.slice());
    let chosen = 0;
    let logProb = 0;
    if (cands.length > 1) {
      const z = cands.map((c) => candidateScore(w, state, c.feat));
      const p = softmax(z);
      chosen = sampleIndex(p, rnd);
      logProb = Math.log(Math.max(p[chosen], 1e-12));
    }
    decisions.push({ seat, state, feats, chosen, logProb });
    const c = cands[chosen];
    const action: DealAction = c.pass || !c.option
      ? { kind: 'pass' }
      : { kind: 'play', cards: c.option.cards };
    const res = applyGameAction(g, action);
    if (res.error) throw new Error(`训练模拟出错: ${res.error}`);
    g = res.game;
  }
  if (g.phase !== 'deal-end' || !g.result) throw new Error('单副模拟未正常结束');
  return { decisions, winnerTeam: g.result.winnerTeam, delta: g.result.delta, snapIdx: opp.snapIdx };
}

/** 按座位各自时间序的 GAE（γ=1，终局 R=±delta，无中间奖励） */
function gaeForEpisode(ep: PpoEpisode, w: LearnedWeights, lambda: number): { adv: number[]; ret: number[] } {
  const n = ep.decisions.length;
  const adv = new Array<number>(n).fill(0);
  const ret = new Array<number>(n).fill(0);
  for (const seat of [0, 1, 2, 3] as Seat[]) {
    const idxs: number[] = [];
    for (let i = 0; i < n; i++) if (ep.decisions[i].seat === seat) idxs.push(i);
    if (idxs.length === 0) continue;
    const R = teamOf(seat) === ep.winnerTeam ? ep.delta : -ep.delta;
    const vals = idxs.map((i) => valueOf(w, ep.decisions[i].state));
    let gae = 0;
    for (let k = idxs.length - 1; k >= 0; k--) {
      const nextV = k === idxs.length - 1 ? 0 : vals[k + 1];
      const r = k === idxs.length - 1 ? R : 0;
      const delta = r + nextV - vals[k];
      gae = delta + lambda * gae;
      adv[idxs[k]] = gae;
      ret[idxs[k]] = gae + vals[k];
    }
  }
  return { adv, ret };
}

// ── 行为克隆（BC）热启动：模仿启发式 ─────────────────────

interface BCSample {
  readonly state: number[];
  readonly feats: number[][];
  readonly target: number;
}

function sameCards(a: readonly Card[], b: readonly Card[]): boolean {
  if (a.length !== b.length) return false;
  const ids = new Set(a.map((c) => c.id));
  return b.every((c) => ids.has(c.id));
}

function matchCandidate(cands: readonly LearnedCandidate[], act: AiAction): number {
  if (act.kind === 'pass') return cands.findIndex((c) => c.pass);
  return cands.findIndex((c) => !c.pass && !!c.option && sameCards(c.option.cards, act.cards));
}

/** 用启发式打一副（单副模式），记录「(状态, 候选集, 启发式选的候选)」——BC 监督数据 */
function heuristicEpisode(seed: number): BCSample[] {
  let g = newGame({ mode: 'single', seed });
  const out: BCSample[] = [];
  let guard = 0;
  while (g.phase === 'playing' && guard < 50000) {
    guard += 1;
    const deal = g.deal!;
    const seat = deal.turn;
    const ctx: RuleContext = { level: deal.level, variantId: 'official' };
    const view = aiViewOf(deal, seat);
    const act = suggestAction(view, ctx);
    const state = stateFeatures(view, ctx);
    const cands = buildCandidates(view, ctx);
    const target = matchCandidate(cands, act);
    if (target >= 0) {
      out.push({ state, feats: cands.map((c) => c.feat.slice()), target });
    }
    const res = applyGameAction(g, act);
    if (res.error) throw new Error(`BC 模拟出错: ${res.error}`);
    g = res.game;
  }
  return out;
}

/** 在当前权重下，BC 验证集上「argmax = 启发式选择」的一致率 */
function bcAccuracy(w: LearnedWeights, count: number, seedBase: number): number {
  let ok = 0;
  let total = 0;
  for (let i = 0; i < count; i++) {
    const samples = heuristicEpisode(mixSeed(seedBase, i + 1));
    for (const s of samples) {
      let best = 0;
      let bestScore = -Infinity;
      for (let k = 0; k < s.feats.length; k++) {
        const sc = candidateScore(w, s.state, s.feats[k]);
        if (sc > bestScore) {
          bestScore = sc;
          best = k;
        }
      }
      total += 1;
      if (best === s.target) ok += 1;
    }
  }
  return total > 0 ? ok / total : 0;
}

function clipGradNorm(gflat: Float64Array, maxNorm: number): void {
  let norm2 = 0;
  for (let i = 0; i < gflat.length; i++) norm2 += gflat[i] * gflat[i];
  const norm = Math.sqrt(norm2);
  if (norm > maxNorm) {
    const k = maxNorm / norm;
    for (let i = 0; i < gflat.length; i++) gflat[i] *= k;
  }
}

function fmt(x: number): string {
  const v = Number(x.toFixed(5));
  return Object.is(v, -0) ? '0' : String(v);
}

function weightsToTs(w: LearnedWeights, meta: string): string {
  const lines: string[] = [];
  lines.push('// 学习型 AI 权重 —— 由 scripts/train-learned.ts 生成（npm run ai:train），勿手改');
  lines.push(`// ${meta}`);
  lines.push("import type { LearnedWeights } from './aiLearned';");
  lines.push('');
  lines.push('export const LEARNED_WEIGHTS: LearnedWeights = {');
  lines.push(`  hidden: ${w.hidden},`);
  lines.push(`  valueHidden: ${w.valueHidden},`);
  lines.push(`  inputDim: ${w.inputDim},`);
  lines.push(`  stateDim: ${w.stateDim},`);
  lines.push(`  w1: [${w.w1.map(fmt).join(',')}],`);
  lines.push(`  b1: [${w.b1.map(fmt).join(',')}],`);
  lines.push(`  w2: [${w.w2.map(fmt).join(',')}],`);
  lines.push(`  b2: ${fmt(w.b2)},`);
  lines.push(`  wv1: [${w.wv1.map(fmt).join(',')}],`);
  lines.push(`  bv1: [${w.bv1.map(fmt).join(',')}],`);
  lines.push(`  wv2: [${w.wv2.map(fmt).join(',')}],`);
  lines.push(`  bv2: ${fmt(w.bv2)},`);
  lines.push('};');
  return `${lines.join('\n')}\n`;
}

function main(): void {
  const deals = Math.max(1, Math.floor(argNum('deals', 3000)));
  const batchSize = Math.max(1, Math.floor(argNum('batch', 32)));
  const lr = argNum('lr', 0.003);
  const seed = Math.floor(argNum('seed', 1));
  let hidden = Math.max(1, Math.floor(argNum('hidden', HIDDEN_DIM)));
  const outPath = resolve(process.cwd(), argStr('out', 'src/game/learnedWeights.ts'));
  const bcDeals = Math.max(0, Math.floor(argNum('bc-deals', 200)));
  const bcEpochs = Math.max(1, Math.floor(argNum('bc-epochs', 3)));
  const bcLr = argNum('bc-lr', 0.003);
  const bcBatch = Math.max(1, Math.floor(argNum('bc-batch', 4)));
  const initMode = argStr('init', 'random');
  const algo = argStr('algo', 'reinforce');
  const ppoEpochs = Math.max(1, Math.floor(argNum('epochs', 5)));
  const lrCosine = argFlag('lr-cosine', true);
  const clipEps = argNum('clip', 0.2);
  const gaeLambda = argNum('lambda', 0.95);
  const oppHeuristic = Math.min(1, Math.max(0, argNum('opp-heuristic', 0.15)));
  const leagueDir = argStr('league', '');
  const leagueFrac = Math.min(1, Math.max(0, argNum('league-frac', 0.45)));
  const curriculum = argNum('curriculum', 0) > 0;
  const snapEvery = Math.max(0, Math.floor(argNum('snap-every', 5000)));

  let w: LearnedWeights;
  if (initMode === 'current') {
    // 从现有 learnedWeights.ts 起步（例：KSCB BC 之后接自博弈 RL）
    w = LEARNED_WEIGHTS;
    hidden = w.hidden;
    if (w.valueHidden !== VALUE_HIDDEN || w.inputDim !== INPUT_DIM || w.stateDim !== STATE_DIM) {
      console.log(
        `[init] current 权重维度 valueHidden ${w.valueHidden}→${VALUE_HIDDEN} · stateDim ${w.stateDim}→${STATE_DIM} `
        + `· inputDim ${w.inputDim}→${INPUT_DIM} → resizeLearnedWeights（append-only 零权重扩张）`,
      );
      w = resizeLearnedWeights(w, STATE_DIM, INPUT_DIM, VALUE_HIDDEN); // append-only 特征布局：旧特征原位
    }
  } else {
    w = initLearnedWeights(hidden, VALUE_HIDDEN, INPUT_DIM, STATE_DIM, (seed ^ 0x9e3779b9) >>> 0);
  }
  const valueHidden = w.valueHidden;
  const dim = weightCount(hidden, valueHidden, INPUT_DIM, STATE_DIM);
  const adam = new Adam(lr, dim);
  const t0 = Date.now();

  // ── R3-S8：联赛对手池（--league <dir> → *.json 快照；维度不符跳过） ──
  const pool: LeagueEntry[] = [];
  if (leagueDir) {
    const dir = resolve(process.cwd(), leagueDir);
    const files = readdirSync(dir).filter((f) => f.endsWith('.json')).sort();
    for (const f of files) {
      try {
        const p = loadPolicyJson(resolve(dir, f));
        if (p.hidden !== hidden || p.inputDim !== INPUT_DIM || p.stateDim !== STATE_DIM) continue;
        pool.push({ name: f, policy: p, emaWin: 0.5 });
      } catch (e) {
        console.log(`[league] 跳过 ${f}: ${(e as Error).message}`);
      }
    }
    console.log(`[league] 读入 ${pool.length}/${files.length} 条快照（${dir} · 维度 ${hidden}/${INPUT_DIM}/${STATE_DIM}）`);
  }
  const leagueCfg: LeagueCfg = { pool, oppHeuristic, leagueFrac, curriculum, deals };

  // ── 阶段 1：行为克隆（BC）热启动 —— 模仿启发式 ──
  if (bcDeals > 0) {
    const bcAdam = new Adam(bcLr, dim);
    const tBC = Date.now();
    const bcTotalSteps = Math.ceil(bcDeals / bcBatch) * bcEpochs;
    let bcStep = 0;
    for (let epoch = 1; epoch <= bcEpochs; epoch++) {
      for (let d0 = 0; d0 < bcDeals; d0 += bcBatch) {
        const nDeals = Math.min(bcBatch, bcDeals - d0);
        const grads = zeroGrads(w);
        for (let i = 0; i < nDeals; i++) {
          const samples = heuristicEpisode(mixSeed(seed, 500000 + d0 + i + 1));
          for (const s of samples) {
            accumulatePolicyGrad(w, grads, s.state, s.feats, s.target, 1);
          }
        }
        const flat = flattenWeights(w);
        const gflat = flattenGrads(grads, hidden, valueHidden, INPUT_DIM, STATE_DIM);
        clipGradNorm(gflat, 5);
        if (lrCosine) bcAdam.setLr(cosineLr(bcLr, bcStep / Math.max(1, bcTotalSteps)));
        bcStep += 1;
        bcAdam.step(flat, gflat);
        w = unflattenWeights(flat, hidden, valueHidden, INPUT_DIM, STATE_DIM);
      }
      const acc = bcAccuracy(w, 12, mixSeed(seed, 777));
      console.log(
        `[BC epoch ${epoch}/${bcEpochs}] deals=${bcDeals} 验证一致率=${(acc * 100).toFixed(1)}% `
        + `| ${((Date.now() - tBC) / 1000).toFixed(1)}s`,
      );
    }
  }

  let done = 0;
  let batchNo = 0;
  let windowTeam0 = 0; // 记录窗口内「座位 0/2 队」的 signed delta 均值（自博弈下应≈0）
  let windowDeals = 0;
  let totalDecisions = 0;
  const rlTotalSteps = (algo === 'ppo' ? ppoEpochs : 1) * Math.ceil(deals / batchSize);
  let rlStep = 0;

  if (algo === 'ppo') {
    // ── PPO + GAE（按座位时间序；γ=1，λ=gaeLambda；clip=clipEps；多 epoch） ──
    while (done < deals) {
      const n = Math.min(batchSize, deals - done);
      const samples: PpoDecision[] = [];
      const advs: number[] = [];
      const rets: number[] = [];
      for (let i = 0; i < n; i++) {
        const dealSeed = mixSeed(seed, done + i + 1);
        const ep = sampleEpisodePpo(w, dealSeed, done + i, leagueCfg);
        windowTeam0 += ep.winnerTeam === 0 ? ep.delta : -ep.delta;
        windowDeals += 1;
        updatePfsp(pool, ep.snapIdx, ep.winnerTeam);
        const { adv, ret } = gaeForEpisode(ep, w, gaeLambda);
        for (let k = 0; k < ep.decisions.length; k++) {
          samples.push(ep.decisions[k]);
          advs.push(adv[k]);
          rets.push(ret[k]);
        }
      }
      totalDecisions += samples.length;

      // 优势归一化（batch 内）
      let mean = 0;
      for (const a of advs) mean += a;
      mean /= Math.max(1, advs.length);
      let vsum = 0;
      for (const a of advs) vsum += (a - mean) * (a - mean);
      const sd = Math.sqrt(vsum / Math.max(1, advs.length)) + 1e-8;
      const advN = advs.map((a) => (a - mean) / sd);

      for (let epoch = 1; epoch <= ppoEpochs; epoch++) {
        const grads = zeroGrads(w);
        for (let i = 0; i < samples.length; i++) {
          const s = samples[i];
          const newLog = logProbOf(w, s.state, s.feats, s.chosen);
          const ratio = Math.exp(newLog - s.logProb);
          const A = advN[i];
          const clipped = A >= 0 ? ratio > 1 + clipEps : ratio < 1 - clipEps;
          if (!clipped) accumulatePolicyGrad(w, grads, s.state, s.feats, s.chosen, A * ratio);
          accumulateValueGrad(w, grads, s.state, rets[i]);
        }
        const flat = flattenWeights(w);
        const gflat = flattenGrads(grads, hidden, valueHidden, INPUT_DIM, STATE_DIM);
        clipGradNorm(gflat, 5);
        if (lrCosine) adam.setLr(cosineLr(lr, rlStep / Math.max(1, rlTotalSteps)));
        rlStep += 1;
        adam.step(flat, gflat);
        w = unflattenWeights(flat, hidden, valueHidden, INPUT_DIM, STATE_DIM);
      }

      done += n;
      if (leagueDir && snapEvery > 0
        && Math.floor(done / snapEvery) > Math.floor((done - n) / snapEvery)) {
        pool.push({ name: `self-${done}`, policy: policyOf(w), emaWin: 0.5 }); // 每 N 副：当前权重快照入池
      }
      batchNo += 1;
      if (batchNo % 5 === 0 || done >= deals) {
        const sec = (Date.now() - t0) / 1000;
        const team0 = windowDeals > 0 ? windowTeam0 / windowDeals : 0;
        console.log(
          `[ppo batch ${batchNo}] deals=${done}/${deals} decisions=${totalDecisions} `
          + `| 自博弈团队0 平均升级分=${team0.toFixed(3)} | ${sec.toFixed(1)}s`,
        );
        windowTeam0 = 0;
        windowDeals = 0;
      }
    }
  } else {
    // ── REINFORCE + 价值 baseline（默认） ──
    while (done < deals) {
      const n = Math.min(batchSize, deals - done);
      const grads = zeroGrads(w);
      for (let i = 0; i < n; i++) {
        const dealSeed = mixSeed(seed, done + i + 1);
        const ep = sampleEpisode(w, dealSeed, done + i, leagueCfg);
        windowTeam0 += ep.winnerTeam === 0 ? ep.delta : -ep.delta;
        windowDeals += 1;
        updatePfsp(pool, ep.snapIdx, ep.winnerTeam);
        for (const d of ep.decisions) {
          const ret = teamOf(d.seat) === ep.winnerTeam ? ep.delta : -ep.delta;
          const adv = ret - valueOf(w, d.state);
          const sample: DecisionSample = {
            state: d.state, feats: d.feats, chosen: d.chosen, advantage: adv, ret,
          };
          accumulateDecisionGrad(w, grads, sample);
          totalDecisions += 1;
        }
      }

      const flat = flattenWeights(w);
      const gflat = flattenGrads(grads, hidden, valueHidden, INPUT_DIM, STATE_DIM);
      clipGradNorm(gflat, 5);
      if (lrCosine) adam.setLr(cosineLr(lr, rlStep / Math.max(1, rlTotalSteps)));
      rlStep += 1;
      adam.step(flat, gflat);
      w = unflattenWeights(flat, hidden, valueHidden, INPUT_DIM, STATE_DIM);

      done += n;
      if (leagueDir && snapEvery > 0
        && Math.floor(done / snapEvery) > Math.floor((done - n) / snapEvery)) {
        pool.push({ name: `self-${done}`, policy: policyOf(w), emaWin: 0.5 }); // 每 N 副：当前权重快照入池
      }
      batchNo += 1;
      if (batchNo % 5 === 0 || done >= deals) {
        const sec = (Date.now() - t0) / 1000;
        const team0 = windowDeals > 0 ? windowTeam0 / windowDeals : 0;
        console.log(
          `[batch ${batchNo}] deals=${done}/${deals} decisions=${totalDecisions} `
          + `| 自博弈团队0 平均升级分=${team0.toFixed(3)} | ${sec.toFixed(1)}s`,
        );
        windowTeam0 = 0;
        windowDeals = 0;
      }
    }
  }

  const sec = (Date.now() - t0) / 1000;
  const meta = `algo=${algo} bc=${bcDeals}x${bcEpochs} deals=${deals} batch=${batchSize} lr=${lr} seed=${seed}`
    + ` hidden=${hidden} valueHidden=${valueHidden}`
    + (algo === 'ppo' ? ` epochs=${ppoEpochs} clip=${clipEps} lambda=${gaeLambda}` : '')
    + (lrCosine ? ' cosine' : '')
    + (oppHeuristic > 0 ? ` oppH=${oppHeuristic}` : '')
    + (leagueDir ? ` league=${leagueFrac} curriculum=${curriculum ? 1 : 0} snapEvery=${snapEvery}` : '')
    + ` decisions=${totalDecisions} time=${sec.toFixed(1)}s`;
  writeFileSync(outPath, weightsToTs(w, meta), 'utf8');
  console.log(`已写入 ${outPath}（${meta}）`);
}

main();
