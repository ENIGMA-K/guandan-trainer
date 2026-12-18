/**
 * KSCB v3 → v4 校准（listwise logistic）+ v3/v4 对比
 *
 * 用法: npx tsx scripts/kscb_calibrate.ts [leads-jsonl]
 * 默认读取 ../../../notes/kscb-leads-round0.jsonl（由 kscb_leads.py 生成）
 *
 * 做法（参考 CardKS 的人类专家校准）：
 *   1. 对每个 lead 决策点：枚举当前手牌的全部合法出牌候选 a（generateCandidates 全 pivot 并集，按 comboRankSignature 去重）
 *   2. V(a) = 子问题最优（v3 的 DP bestScore）给出的「含 a 的最佳拆法」；取出该拆法的 7 维特征
 *      f = [−H, C, B, R, RET, GB, −RES]
 *   3. 用 listwise logistic 拟合 7 维权重 w（初始化 = v3 权重）
 *   4. 比较 v3 与 v4（连续 / 取整）在留出集上的指标
 */
import { readFileSync } from 'node:fs';
import {
  stateFromCards, stateKey, subtractState, generateCandidates, firstNonZeroIdx,
  totalCards, sumCounts, emptyUse, type HandState,
} from '../src/rule';
import {
  candidateValue, comboRankSignature, comboSignatureFromCards,
  candidateControlCount, candidateBombValue, candidateRankValue,
  candidateGroupBase, candidateResidue,
} from '../src/solver';
import { EVAL_WEIGHTS, computeReturnValue } from '../src/evaluate';
import type { Card, ComboDesc, RuleContext, UsageCandidate } from '../src/types';

const WH = EVAL_WEIGHTS.WH;
const SUIT_BY: Record<number, Card['suit']> = { 1: 'spade', 2: 'heart', 3: 'club', 4: 'diamond' };

function cardsFromTiles(tiles: number[]): Card[] {
  const used = new Map<string, number>();
  return tiles.map((t) => {
    let suit: Card['suit'];
    let rank: number;
    if (t === 94) { suit = 'joker'; rank = 15; }
    else if (t === 95) { suit = 'joker'; rank = 16; }
    else { suit = SUIT_BY[t >> 4]; const v = t & 0xF; rank = v === 1 ? 14 : v; }
    const key = `${suit}-${rank}`;
    const d = used.get(key) ?? 0;
    used.set(key, d + 1);
    return { id: `${key}-${d}`, deck: (d % 2) as 0 | 1, suit, rank };
  });
}

function makeDP(st: HandState, ctx: RuleContext) {
  const memo = new Map<string, number>();
  const wildSingle: UsageCandidate = { type: 'single', use: emptyUse(), wildUse: 1, size: 1, keyRank: ctx.level };
  const wildStep = candidateValue(wildSingle, ctx) - WH;
  function best(s: HandState): number {
    if (totalCards(s) === 0) return 0;
    if (sumCounts(s) === 0) return s.wilds * wildStep;
    const k = stateKey(s);
    const c0 = memo.get(k);
    if (c0 !== undefined) return c0;
    const p = firstNonZeroIdx(s);
    let b = -Infinity;
    for (const c of generateCandidates(s, p, ctx)) {
      const v = candidateValue(c, ctx) - WH + best(subtractState(s, c));
      if (v > b) b = v;
    }
    memo.set(k, b);
    return b;
  }
  best(st);
  function path(s: HandState): UsageCandidate[] {
    const out: UsageCandidate[] = [];
    let t = best(s);
    while (totalCards(s) > 0) {
      if (sumCounts(s) === 0) { for (let i = 0; i < s.wilds; i++) out.push(wildSingle); break; }
      const p = firstNonZeroIdx(s);
      let found = false;
      for (const c of generateCandidates(s, p, ctx)) {
        const nx = subtractState(s, c);
        const step = candidateValue(c, ctx) - WH;
        if (step + best(nx) === t) { out.push(c); s = nx; t -= step; found = true; break; }
      }
      if (!found) break;
    }
    return out;
  }
  return { best, path };
}

/** v3 的 7 维特征：f = [−H, C, B, R, RET, GB, −RES] */
function featOf(path: UsageCandidate[], ctx: RuleContext): number[] {
  let C = 0, B = 0, R = 0, GB = 0, RES = 0;
  const descs: ComboDesc[] = [];
  for (const c of path) {
    C += candidateControlCount(c, ctx);
    B += candidateBombValue(c);
    R += candidateRankValue(c, ctx);
    GB += candidateGroupBase(c);
    RES += candidateResidue(c, ctx);
    descs.push({ type: c.type, size: c.size, keyRank: c.keyRank });
  }
  return [-path.length, C, B, R, computeReturnValue(descs, ctx).returnValue, GB, -RES];
}

interface Lead { sid: string; level: number; hand: number[]; action: number[] }
interface StateData { feats: number[][]; expert: number }

const dataPath = process.argv[2] ?? new URL('../../../notes/kscb-leads-round0.jsonl', import.meta.url).pathname;
const all: Lead[] = readFileSync(dataPath, 'utf8').trim().split('\n').map((l) => JSON.parse(l) as Lead);

const data: StateData[] = [];
let missing = 0;
const t0 = Date.now();
let candTotal = 0;
for (const s of all) {
  const ctx: RuleContext = { level: s.level, variantId: 'official' };
  const st = stateFromCards(cardsFromTiles(s.hand), ctx);
  const bySig = new Map<string, UsageCandidate>();
  for (let i = 0; i < 54; i++) if (st.counts[i] > 0) {
    for (const c of generateCandidates(st, i, ctx)) bySig.set(comboRankSignature(c), c);
  }
  const dp = makeDP(st, ctx);
  const expertSig = comboSignatureFromCards(cardsFromTiles(s.action), ctx);
  const items: Array<{ sig: string; f: number[] }> = [];
  for (const [sig, c] of bySig) {
    items.push({ sig, f: featOf([c, ...dp.path(subtractState(st, c))], ctx) });
  }
  const ex = items.findIndex((x) => x.sig === expertSig);
  if (ex < 0) { missing++; continue; }
  candTotal += items.length;
  data.push({ feats: items.map((x) => x.f), expert: ex });
}
const W3 = [EVAL_WEIGHTS.WH, EVAL_WEIGHTS.WC, EVAL_WEIGHTS.WB, EVAL_WEIGHTS.WR, EVAL_WEIGHTS.WRET, EVAL_WEIGHTS.WG, EVAL_WEIGHTS.WS];

const dot = (w: number[], f: number[]): number => {
  let s = 0;
  for (let j = 0; j < w.length; j++) s += w[j] * f[j];
  return s;
};

interface Metrics { inTop: string; expTop: string; top5: string; avgRank: string }
function metrics(w: number[], ds: StateData[]): Metrics {
  let inTop = 0, expTop = 0, top5 = 0, sumRank = 0;
  for (const d of ds) {
    const sc = d.feats.map((f) => dot(w, f));
    const ex = sc[d.expert];
    let gt = 0, eq = 0;
    for (let i = 0; i < sc.length; i++) {
      if (sc[i] > ex) gt++;
      else if (i !== d.expert && sc[i] === ex) eq++;
    }
    const tie = eq + 1;
    if (gt === 0) { inTop++; expTop += 1 / tie; }
    if (gt < 5) top5++;
    sumRank += 1 + gt + (tie - 1) / 2;
  }
  const n = ds.length;
  return {
    inTop: (inTop / n * 100).toFixed(2),
    expTop: (expTop / n * 100).toFixed(2),
    top5: (top5 / n * 100).toFixed(2),
    avgRank: (sumRank / n).toFixed(2),
  };
}

const train = data.filter((_, i) => i % 5 !== 0);
const val = data.filter((_, i) => i % 5 === 0);

console.log('=== KSCB v3 → v4 校准 ===');
console.log(`leads=${all.length} usable=${data.length} missing=${missing} avgCandidates=${(candTotal / data.length).toFixed(1)} elapsed=${Date.now() - t0}ms`);
console.log(`split: train=${train.length} val=${val.length} (index % 5 === 0 → val)`);
console.log('');
console.log('v3   val:', JSON.stringify(metrics(W3, val)));

// listwise logistic（初始 = v3 权重）
const w = W3.slice();
for (let iter = 0; iter < 200; iter++) {
  const grad = new Array(w.length).fill(0);
  for (const d of train) {
    const logits = d.feats.map((f) => dot(w, f));
    const mx = Math.max(...logits);
    const ex = logits.map((z) => Math.exp(z - mx));
    const Z = ex.reduce((a, b) => a + b, 0);
    for (let k = 0; k < d.feats.length; k++) {
      const g = (k === d.expert ? 1 : 0) - ex[k] / Z;
      for (let j = 0; j < w.length; j++) grad[j] += g * d.feats[k][j];
    }
  }
  const lr = 0.02 / Math.sqrt(iter + 1);
  for (let j = 0; j < w.length; j++) w[j] += lr * grad[j] / train.length;
}
console.log('v4-cont w:', w.map((x) => x.toFixed(2)).join(', '));
console.log('v4-cont val:', JSON.stringify(metrics(w, val)));

const w4int = w.map((x) => Math.max(1, Math.round(x)));
console.log('v4-int  w:', w4int.join(', '), '  == v3 ?', w4int.join(',') === W3.join(','));
console.log('v4-int  val:', JSON.stringify(metrics(w4int, val)));

// 对照：v2 类似量（去掉 GB / RES / RET 的 v2 特征：C,B,R + RET）
console.log('v2-like val:', JSON.stringify(metrics([EVAL_WEIGHTS.WH, EVAL_WEIGHTS.WC, EVAL_WEIGHTS.WB, EVAL_WEIGHTS.WR, EVAL_WEIGHTS.WRET, 0, 0], val)));
