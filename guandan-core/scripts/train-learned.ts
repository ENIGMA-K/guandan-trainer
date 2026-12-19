// 学习型 AI（DanKS 式·轻量）自博弈训练：REINFORCE + 线性价值 baseline，Adam 更新
//
// 用法：npm run ai:train -- [--deals 3000] [--batch 32] [--lr 0.003] [--seed 1]
//                            [--hidden 32] [--out src/game/learnedWeights.ts]
//
// 环境：newGame({ mode:'single', seed }) 随级牌单副（无进贡），applyGameAction 走到底。
// 自博弈：四家共用同一网络，每步按 softmax 采样候选；整副奖励 r = 本队头游 ? +delta : −delta。
// 训练：损失 = −adv·log π(chosen) + 0.5·(V(s) − r)²；mini-batch 累梯度 →（全局范数裁剪）→ Adam。

import { writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { Card, RuleContext } from '../src/types';
import { newGame, applyGameAction } from '../src/game/game';
import { aiViewOf } from '../src/game/aiView';
import { suggestAction, type AiAction } from '../src/game/ai';
import {
  buildCandidates, stateFeatures, softmax, candidateScore, valueOf,
  STATE_DIM, INPUT_DIM, HIDDEN_DIM,
  type LearnedCandidate, type LearnedWeights,
} from '../src/game/aiLearned';
import {
  initLearnedWeights, zeroGrads, accumulateDecisionGrad, accumulatePolicyGrad,
  flattenWeights, flattenGrads, unflattenWeights, Adam, weightCount,
  type DecisionSample,
} from '../src/game/aiLearnedTrain';
import { mulberry32, mixSeed } from '../src/game/rng';
import { teamOf, type DealAction, type Seat, type TeamId } from '../src/game/types';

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
}

function sampleIndex(p: readonly number[], rnd: () => number): number {
  let x = rnd();
  for (let i = 0; i < p.length; i++) {
    x -= p[i];
    if (x <= 0) return i;
  }
  return p.length - 1;
}

/** 打一副（单副模式），四家按当前网络 softmax 采样，记录所有决策 */
function sampleEpisode(w: LearnedWeights, seed: number): Episode {
  let g = newGame({ mode: 'single', seed });
  const decisions: EpisodeDecision[] = [];
  const rnd = mulberry32(mixSeed(seed, 0x51ed));
  let guard = 0;
  while (g.phase === 'playing' && guard < 50000) {
    guard += 1;
    const deal = g.deal!;
    const seat = deal.turn;
    const ctx: RuleContext = { level: deal.level, variantId: 'official' };
    const view = aiViewOf(deal, seat);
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
  return { decisions, winnerTeam: g.result.winnerTeam, delta: g.result.delta };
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
  lines.push(`  inputDim: ${w.inputDim},`);
  lines.push(`  stateDim: ${w.stateDim},`);
  lines.push(`  w1: [${w.w1.map(fmt).join(',')}],`);
  lines.push(`  b1: [${w.b1.map(fmt).join(',')}],`);
  lines.push(`  w2: [${w.w2.map(fmt).join(',')}],`);
  lines.push(`  b2: ${fmt(w.b2)},`);
  lines.push(`  wv: [${w.wv.map(fmt).join(',')}],`);
  lines.push(`  bv: ${fmt(w.bv)},`);
  lines.push('};');
  return `${lines.join('\n')}\n`;
}

function main(): void {
  const deals = Math.max(1, Math.floor(argNum('deals', 3000)));
  const batchSize = Math.max(1, Math.floor(argNum('batch', 32)));
  const lr = argNum('lr', 0.003);
  const seed = Math.floor(argNum('seed', 1));
  const hidden = Math.max(1, Math.floor(argNum('hidden', HIDDEN_DIM)));
  const outPath = resolve(process.cwd(), argStr('out', 'src/game/learnedWeights.ts'));
  const bcDeals = Math.max(0, Math.floor(argNum('bc-deals', 200)));
  const bcEpochs = Math.max(1, Math.floor(argNum('bc-epochs', 3)));
  const bcLr = argNum('bc-lr', 0.003);
  const bcBatch = Math.max(1, Math.floor(argNum('bc-batch', 4)));

  let w = initLearnedWeights(hidden, INPUT_DIM, STATE_DIM, (seed ^ 0x9e3779b9) >>> 0);
  const dim = weightCount(hidden, INPUT_DIM, STATE_DIM);
  const adam = new Adam(lr, dim);
  const t0 = Date.now();

  // ── 阶段 1：行为克隆（BC）热启动 —— 模仿启发式 ──
  if (bcDeals > 0) {
    const bcAdam = new Adam(bcLr, dim);
    const tBC = Date.now();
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
        const gflat = flattenGrads(grads, hidden, INPUT_DIM, STATE_DIM);
        clipGradNorm(gflat, 5);
        bcAdam.step(flat, gflat);
        w = unflattenWeights(flat, hidden, INPUT_DIM, STATE_DIM);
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

  while (done < deals) {
    const n = Math.min(batchSize, deals - done);
    const grads = zeroGrads(w);
    for (let i = 0; i < n; i++) {
      const dealSeed = mixSeed(seed, done + i + 1);
      const ep = sampleEpisode(w, dealSeed);
      windowTeam0 += ep.winnerTeam === 0 ? ep.delta : -ep.delta;
      windowDeals += 1;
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
    const gflat = flattenGrads(grads, hidden, INPUT_DIM, STATE_DIM);
    clipGradNorm(gflat, 5);
    adam.step(flat, gflat);
    w = unflattenWeights(flat, hidden, INPUT_DIM, STATE_DIM);

    done += n;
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

  const sec = (Date.now() - t0) / 1000;
  const meta = `bc=${bcDeals}x${bcEpochs} deals=${deals} batch=${batchSize} lr=${lr} seed=${seed} hidden=${hidden} `
    + `decisions=${totalDecisions} time=${sec.toFixed(1)}s`;
  writeFileSync(outPath, weightsToTs(w, meta), 'utf8');
  console.log(`已写入 ${outPath}（${meta}）`);
}

main();
