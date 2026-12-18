/**
 * 差异审计：v2 vs v3 综合分最优解（objective = score，不含回手分；与 solver DP 口径一致）
 * 用法：npx tsx scripts/audit-v2-v3.ts [n10] [n13] [n27] [seed]
 * 默认：n10=100, n13=60, n27=8, seed=42
 */
import { readFileSync } from 'node:fs';
import { makeDeck, parseHand } from '../src/cards';
import {
  stateFromCards, stateKey, subtractState, generateCandidates, firstNonZeroIdx,
  totalCards, sumCounts, emptyUse, type HandState,
} from '../src/rule';
import {
  candidateValue, candidateControlCount, candidateBombValue, candidateRankValue,
  comboRankSignature,
} from '../src/solver';
import { EVAL_WEIGHTS } from '../src/evaluate';
import type { Card, RuleContext, UsageCandidate } from '../src/types';

const WH = EVAL_WEIGHTS.WH;

/** v2 综合分里单个候选的贡献（= v3 candidateValue − 组合基础 + 碎片负债） */
function v2Value(c: UsageCandidate, ctx: RuleContext): number {
  return EVAL_WEIGHTS.WC * candidateControlCount(c, ctx)
    + EVAL_WEIGHTS.WB * candidateBombValue(c)
    + EVAL_WEIGHTS.WR * candidateRankValue(c, ctx);
}
function v3Value(c: UsageCandidate, ctx: RuleContext): number {
  return candidateValue(c, ctx);
}

interface PathScore {
  score: number;
  path: UsageCandidate[];
  truncated: boolean;
}

function bestScorePath(cards: readonly Card[], ctx: RuleContext,
  val: (c: UsageCandidate) => number, timeoutMs: number): PathScore {
  const start = stateFromCards(cards, ctx);
  const memo = new Map<string, number>();
  const started = Date.now();
  let truncated = false;
  const wildSingle: UsageCandidate = { type: 'single', use: emptyUse(), wildUse: 1, size: 1, keyRank: ctx.level };
  const wildStep = val(wildSingle) - WH;

  function best(s: HandState): number {
    if (totalCards(s) === 0) return 0;
    if (sumCounts(s) === 0) return s.wilds * wildStep;
    const key = stateKey(s);
    const cached = memo.get(key);
    if (cached !== undefined) return cached;
    if (Date.now() - started > timeoutMs) { truncated = true; return -1e9; }
    const pivot = firstNonZeroIdx(s);
    let b = -Infinity;
    for (const c of generateCandidates(s, pivot, ctx)) {
      const v = val(c) - WH + best(subtractState(s, c));
      if (v > b) b = v;
    }
    memo.set(key, b);
    return b;
  }

  const score = best(start);
  const path: UsageCandidate[] = [];
  let s = start;
  let target = score;
  let guard = 0;
  while (totalCards(s) > 0 && guard++ < 40) {
    if (sumCounts(s) === 0) {
      for (let i = 0; i < s.wilds; i++) path.push(wildSingle);
      break;
    }
    const pivot = firstNonZeroIdx(s);
    let found = false;
    for (const c of generateCandidates(s, pivot, ctx)) {
      const next = subtractState(s, c);
      const step = val(c) - WH;
      const rest = memo.get(stateKey(next)) ?? best(next);
      if (step + rest === target) {
        path.push(c);
        s = next;
        target -= step;
        found = true;
        break;
      }
    }
    if (!found) break;
  }
  return { score, path, truncated };
}

function scoreOf(path: readonly UsageCandidate[], ctx: RuleContext, val: (c: UsageCandidate) => number): number {
  let s = 0;
  for (const c of path) s += val(c) - WH;
  return s;
}

function sigOf(path: readonly UsageCandidate[]): string {
  return path.map(comboRankSignature).sort().join(';');
}

const RANK_TXT: Record<number, string> = { 11: 'J', 12: 'Q', 13: 'K', 14: 'A', 15: '小王', 16: '大王' };
function rankTxt(k: number): string { return RANK_TXT[k] ?? String(k); }
function pathTxt(path: readonly UsageCandidate[]): string {
  return path.map((c) => `${c.type}[${rankTxt(c.keyRank)}]`).join(' + ');
}
function handTxt(cards: readonly Card[]): string {
  const suit: Record<string, string> = { spade: 'S', heart: 'H', club: 'C', diamond: 'D' };
  return cards.map((c) => (c.suit === 'joker' ? (c.rank === 16 ? '大' : '小') : `${suit[c.suit]}${rankTxt(c.rank)}`)).join(' ');
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleHand(rand: () => number, n: number): Card[] {
  const deck = makeDeck().slice();
  for (let i = deck.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [deck[i], deck[j]] = [deck[j], deck[i]];
  }
  return deck.slice(0, n);
}

interface FlipCase {
  kind: string; level: number; hand: string;
  path2: string; path3: string;
  s2: number; s3: number; v3Of2: number; v2Of3: number;
}

const args = process.argv.slice(2).map(Number);
const N10 = Number.isFinite(args[0]) ? args[0] : 100;
const N13 = Number.isFinite(args[1]) ? args[1] : 60;
const N27 = Number.isFinite(args[2]) ? args[2] : 8;
const SEED = Number.isFinite(args[3]) ? args[3] : 42;

interface Case { kind: string; level: number; cards: Card[]; handTxt: string }

const cases: Case[] = [];
const anchorsRaw = JSON.parse(readFileSync(new URL('../data/anchors.json', import.meta.url), 'utf8')) as {
  anchors: Array<{ id: string; level: number; hand: string }>;
};
for (const a of anchorsRaw.anchors) {
  cases.push({ kind: `anchor-${a.id}`, level: a.level, cards: parseHand(a.hand), handTxt: a.hand });
}

const rand = mulberry32(SEED);
for (const [n, count] of [[10, N10], [13, N13], [27, N27]] as const) {
  for (let i = 0; i < count; i++) {
    const cards = sampleHand(rand, n);
    const level = 2 + Math.floor(rand() * 13);
    cases.push({ kind: `rand${n}-${i}`, level, cards, handTxt: handTxt(cards) });
  }
}

let both = 0;
let truncatedCount = 0;
const flips: FlipCase[] = [];
const t0 = Date.now();

for (const cs of cases) {
  const ctx: RuleContext = { level: cs.level, variantId: 'official' };
  const r2 = bestScorePath(cs.cards, ctx, (c) => v2Value(c, ctx), 4000);
  const r3 = bestScorePath(cs.cards, ctx, (c) => v3Value(c, ctx), 4000);
  if (r2.truncated || r3.truncated) { truncatedCount++; continue; }
  both++;
  if (sigOf(r2.path) === sigOf(r3.path)) continue;
  const v2Of3 = scoreOf(r3.path, ctx, (c) => v2Value(c, ctx));
  const v3Of2 = scoreOf(r2.path, ctx, (c) => v3Value(c, ctx));
  const strictFlip = v2Of3 < r2.score || v3Of2 < r3.score;
  if (!strictFlip) continue;
  flips.push({
    kind: cs.kind, level: cs.level, hand: cs.handTxt,
    path2: pathTxt(r2.path), path3: pathTxt(r3.path),
    s2: r2.score, s3: r3.score, v3Of2, v2Of3,
  });
}

console.log(`=== 差异审计 v2 → v3 ===`);
console.log(`samples=${cases.length} (anchors=${anchorsRaw.anchors.length}, rand10=${N10}, rand13=${N13}, rand27=${N27}, seed=${SEED})`);
console.log(`scored=${both}, truncated=${truncatedCount}, strict_flips=${flips.length} (${(flips.length / Math.max(1, both) * 100).toFixed(1)}%)`);
console.log(`elapsed=${Date.now() - t0}ms`);
console.log('');
for (const [i, f] of flips.slice(0, 30).entries()) {
  console.log(`#${i + 1} ${f.kind} level=${f.level} 手牌: ${f.hand}`);
  console.log(`   v2最优 (${f.s2}): ${f.path2}`);
  console.log(`   v3最优 (${f.s3}): ${f.path3}`);
  console.log(`   → v2 最优解在 v3 下=${f.v3Of2}；v3 最优解在 v2 下=${f.v2Of3}`);
}
if (flips.length > 30) console.log(`... 共 ${flips.length} 条，其余省略`);
