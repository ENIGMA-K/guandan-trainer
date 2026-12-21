// 教师蒸馏 BC：guandan-rl medium 的决策 → 我们的候选条件化 MLP（交叉熵）
// 数据由 /tmp/gh-guandan/gen_distill.py 生成（紧凑 JSONL）；候选对齐用「精确牌面 type 多重集」
// 用法: npm run ai:distill-bc -- --data <jsonl> [--epochs 1] [--batch 32] [--lr 0.001]
//                                [--init current] [--out src/game/learnedWeights.ts] [--limit 0] [--no-lr-cosine]

import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { Card, ComboDesc, RuleContext } from '../src/types';
import type { AiView, PublicAction } from '../src/game/aiView';
import type { Seat } from '../src/game/types';
import {
  buildCandidates, stateFeatures, candidateScore,
  STATE_DIM, INPUT_DIM, HIDDEN_DIM, VALUE_HIDDEN,
  type LearnedCandidate, type LearnedWeights,
} from '../src/game/aiLearned';
import {
  initLearnedWeights, zeroGrads, accumulatePolicyGrad, flattenWeights, flattenGrads,
  unflattenWeights, Adam, weightCount,
} from '../src/game/aiLearnedTrain';
import { LEARNED_WEIGHTS } from '../src/game/learnedWeights';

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

const SUITS4 = ['spade', 'heart', 'club', 'diamond'] as const;

interface Rec {
  readonly level: number;
  readonly seat: number;
  readonly hand: number[];
  readonly last: { seat: number; desc: ComboDesc; cards: number[] } | null;
  readonly counts: number[];
  readonly finished: number[];
  readonly played: number[];
  readonly hist: { s: number; p: number; d?: ComboDesc }[];
  readonly move: { p: number; types: number[] };
}

function cardsFromTypes(ts: readonly number[]): Card[] {
  const seen = new Map<number, number>();
  const out: Card[] = [];
  for (const t of ts) {
    const k = seen.get(t) ?? 0;
    seen.set(t, k + 1);
    if (t >= 52) {
      out.push({ id: `c${t}-${k}`, deck: (k % 2) as 0 | 1, suit: 'joker', rank: t === 52 ? 15 : 16 });
    } else {
      out.push({ id: `c${t}-${k}`, deck: (k % 2) as 0 | 1, suit: SUITS4[t & 3], rank: (t >> 2) + 2 });
    }
  }
  return out;
}

/** 我们的 Card → guandan-rl 的 type 索引（rankIdx*4 + suitIdx；52=小王 53=大王） */
function typeOfCard(c: Card): number {
  if (c.suit === 'joker') return c.rank === 15 ? 52 : 53;
  const si = c.suit === 'spade' ? 0 : c.suit === 'heart' ? 1 : c.suit === 'club' ? 2 : 3;
  return (c.rank - 2) * 4 + si;
}

function expandView(rec: Rec): AiView {
  const history: PublicAction[] = rec.hist.map((h) => ({
    seat: h.s as Seat,
    kind: h.p ? 'pass' : 'play',
    cards: [],
    desc: h.p ? null : (h.d ?? null),
  }));
  return {
    seat: rec.seat as Seat,
    hand: cardsFromTypes(rec.hand),
    lastPlay: rec.last
      ? { seat: rec.last.seat as Seat, desc: rec.last.desc, cards: cardsFromTypes(rec.last.cards) }
      : null,
    handCounts: rec.counts as unknown as readonly [number, number, number, number],
    finished: rec.finished as unknown as Seat[],
    played: cardsFromTypes(rec.played),
    history,
  };
}

/** 教师动作 → 候选下标（精确牌面 type 多重集）；找不到 → -1 */
function matchTarget(cands: readonly LearnedCandidate[], move: { p: number; types: number[] }): number {
  if (move.p) return cands.findIndex((c) => c.pass);
  const sig = move.types.slice().sort((a, b) => a - b).join(',');
  for (let i = 0; i < cands.length; i++) {
    const c = cands[i];
    if (c.pass || !c.option) continue;
    const ts = c.option.cards.map(typeOfCard).sort((a, b) => a - b).join(',');
    if (ts === sig) return i;
  }
  return -1;
}

function fmt(x: number): string {
  const v = Number(x.toFixed(5));
  return Object.is(v, -0) ? '0' : String(v);
}

function weightsToTs(w: LearnedWeights, meta: string): string {
  const lines: string[] = [];
  lines.push('// 学习型 AI 权重 —— 由 scripts/distill-bc.ts（教师蒸馏 BC）生成，勿手改');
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
  const dataPath = argStr('data', '');
  if (!dataPath) throw new Error('需要 --data <jsonl>');
  const epochs = Math.max(1, Math.floor(argNum('epochs', 1)));
  const batch = Math.max(1, Math.floor(argNum('batch', 32)));
  const lr = argNum('lr', 0.001);
  const seed = Math.floor(argNum('seed', 7));
  const limit = Math.max(0, Math.floor(argNum('limit', 0)));
  const outPath = resolve(process.cwd(), argStr('out', 'src/game/learnedWeights.ts'));
  const lrCosine = !process.argv.includes('--no-lr-cosine');

  let w: LearnedWeights = argStr('init', 'current') === 'current'
    ? LEARNED_WEIGHTS
    : initLearnedWeights(HIDDEN_DIM, VALUE_HIDDEN, INPUT_DIM, STATE_DIM, (seed ^ 0x2545f491) >>> 0);
  if (w.inputDim !== INPUT_DIM || w.stateDim !== STATE_DIM) {
    throw new Error(`权重维度 ${w.inputDim}/${w.stateDim} 与常量 ${INPUT_DIM}/${STATE_DIM} 不符`);
  }
  const hidden = w.hidden;
  const valueHidden = w.valueHidden;
  const adam = new Adam(lr, weightCount(hidden, valueHidden, INPUT_DIM, STATE_DIM));

  const lines = readFileSync(resolve(process.cwd(), dataPath), 'utf8').split('\n').filter((l) => l.length > 0);
  const useLines = limit > 0 ? lines.slice(0, limit) : lines;
  console.log(`distill-bc: lines=${useLines.length} epochs=${epochs} batch=${batch} lr=${lr} hidden=${hidden}`);

  const t0 = Date.now();
  let total = 0;
  let hit = 0;

  for (let epoch = 1; epoch <= epochs; epoch++) {
    let grads = zeroGrads(w);
    let batchSamples = 0;
    let seen = 0;
    let epHit = 0;
    let epAcc = 0;

    const flush = (): void => {
      if (batchSamples === 0) return;
      const flat = flattenWeights(w);
      const gflat = flattenGrads(grads, hidden, valueHidden, INPUT_DIM, STATE_DIM);
      let norm2 = 0;
      for (let i = 0; i < gflat.length; i++) norm2 += gflat[i] * gflat[i];
      const norm = Math.sqrt(norm2);
      if (norm > 5) {
        const k = 5 / norm;
        for (let i = 0; i < gflat.length; i++) gflat[i] *= k;
      }
      if (lrCosine) {
        const p = (epoch - 1 + seen / useLines.length) / epochs;
        adam.setLr(lr * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * Math.min(1, p)))));
      }
      adam.step(flat, gflat);
      w = unflattenWeights(flat, hidden, valueHidden, INPUT_DIM, STATE_DIM);
      grads = zeroGrads(w);
      batchSamples = 0;
    };

    for (let li = 0; li < useLines.length; li++) {
      const rec = JSON.parse(useLines[li]) as Rec;
      const view = expandView(rec);
      const ctx: RuleContext = { level: rec.level, variantId: 'official' };
      const cands = buildCandidates(view, ctx);
      const target = matchTarget(cands, rec.move);
      seen += 1;
      total += 1;
      if (target < 0) continue;
      hit += 1;
      epHit += 1;

      const state = stateFeatures(view, ctx);
      // 贪心 argmax 与教师一致率（更新前）
      let best = 0;
      let bestScore = -Infinity;
      for (let k = 0; k < cands.length; k++) {
        const sc = candidateScore(w, state, cands[k].feat);
        if (sc > bestScore) { bestScore = sc; best = k; }
      }
      if (best === target) epAcc += 1;

      accumulatePolicyGrad(w, grads, state, cands.map((c) => c.feat), target, 1);
      batchSamples += 1;
      if (batchSamples >= batch) flush();

      if (seen % 2000 === 0) {
        console.log(
          `[epoch ${epoch}] ${seen}/${useLines.length} hit=${((100 * epHit) / seen).toFixed(1)}% `
          + `acc=${((100 * epAcc) / epHit).toFixed(1)}% | ${((Date.now() - t0) / 1000).toFixed(0)}s`,
        );
      }
    }
    flush();
  }

  const sec = (Date.now() - t0) / 1000;
  const meta = `distill-bc teacher=guandan-rl-medium lines=${useLines.length} epochs=${epochs} batch=${batch} `
    + `lr=${lr} seed=${seed} hit=${hit}/${total} time=${sec.toFixed(1)}s`;
  writeFileSync(outPath, weightsToTs(w, meta), 'utf8');
  console.log(`已写入 ${outPath}`);
  console.log(meta);
}

main();
