// KSCB 人类对局行为克隆（BC）预训练：KSCB 1305 场人类对局 →（状态, 候选, 人类所选）→ BC 梯度
//
// 数据：raw/datasets/guandan_matches.jsonl.gz（只读；解码见 wiki/synthesis/KSCB-解码与验证-2026-12-19）
//   tile = suit<<4 | value；suit 1=♠ 2=♥ 3=♣ 4=♦ 5=王；value 1=A, 2..13, 14=小王(94), 15=大王(95)
//   event 1 tiles[0] → 级牌（1=A）；event 2 → 四家起手；event 8 data[{from,tile,uid}] → 贡/还贡转移；
//   event 3 = 出牌（pattern + tiles）；event 4 = 过。其余 event 忽略。
//
// 用法：npm run ai:kscb-bc -- [--matches 150] [--epochs 1] [--batch 4] [--lr 0.003] [--seed 1]
//                              [--init random|current] [--out src/game/learnedWeights.ts]
// 之后：npm run ai:train -- --init current --bc-deals 0 --deals 10000 --hidden <同上>  （自博弈 RL 接力）

import { createReadStream, writeFileSync } from 'node:fs';
import { createGunzip } from 'node:zlib';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import type { Card, ComboDesc, RuleContext, Suit } from '../src/types';
import { identifyPlay } from '../src/game/plays';
import {
  buildCandidates, stateFeatures, STATE_DIM, INPUT_DIM, HIDDEN_DIM, VALUE_HIDDEN,
  type LearnedWeights,
} from '../src/game/aiLearned';
import {
  initLearnedWeights, zeroGrads, accumulatePolicyGrad, flattenWeights,
  flattenGrads, unflattenWeights, Adam, weightCount,
} from '../src/game/aiLearnedTrain';
import { teamOf, type Seat } from '../src/game/types';
import type { AiView, PublicAction } from '../src/game/aiView';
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

// ── KSCB 数据形状 ─────────────────────────────────────────

interface KscbEvent {
  event_id?: number;
  uid?: string;
  tiles?: number[];
  pattern?: number;
  data?: unknown;
}

interface KscbRound {
  events?: KscbEvent[];
  players?: Array<{ chair_id?: number; uid?: string }>;
}

interface KscbMatch {
  sample_id?: string;
  rounds?: KscbRound[];
}

// ── tile code → Card ──────────────────────────────────────

function tileToCard(code: number, id: string): Card | null {
  if (code === 94) return { id, deck: 0, suit: 'joker', rank: 15 };
  if (code === 95) return { id, deck: 0, suit: 'joker', rank: 16 };
  const suitN = code >> 4;
  const v = code & 0xf;
  const suit: Suit | null = suitN === 1 ? 'spade' : suitN === 2 ? 'heart'
    : suitN === 3 ? 'club' : suitN === 4 ? 'diamond' : null;
  if (!suit) return null;
  const rank = v === 1 ? 14 : v;
  if (rank < 2 || rank > 14) return null;
  return { id, deck: 0, suit, rank };
}

/** 从 hand 里按 tile code 多重集取牌；不足返回 null */
function takeCardsByCodes(
  hand: readonly Card[],
  codes: readonly number[],
  codeOf: ReadonlyMap<string, number>,
): { taken: Card[]; rest: Card[] } | null {
  const need = new Map<number, number>();
  for (const c of codes) need.set(c, (need.get(c) ?? 0) + 1);
  const taken: Card[] = [];
  const rest: Card[] = [];
  for (const c of hand) {
    const code = codeOf.get(c.id);
    const n = code === undefined ? 0 : (need.get(code) ?? 0);
    if (n > 0) {
      taken.push(c);
      need.set(code as number, n - 1);
    } else {
      rest.push(c);
    }
  }
  for (const n of need.values()) if (n > 0) return null;
  return { taken, rest };
}

function sameCardSet(a: readonly Card[], b: readonly Card[]): boolean {
  if (a.length !== b.length) return false;
  const ids = new Set(a.map((c) => c.id));
  return b.every((c) => ids.has(c.id));
}

// ── 单圈（一副）回放 → BC 样本 ────────────────────────────

interface BcSample {
  readonly state: number[];
  readonly feats: number[][];
  readonly target: number;
}

interface RoundReplay {
  samples: BcSample[];
  decisions: number;
  unmatched: number;
  error: string | null;
}

export function replayRound(round: KscbRound): RoundReplay {
  const res: RoundReplay = { samples: [], decisions: 0, unmatched: 0, error: null };
  const evs = round.events ?? [];

  // 级牌：event 1 —— tiles[0]（value 1 = A）或 data.hostteam.level（host = 打级方；1 = A）
  const e1 = evs.find((e) => e.event_id === 1);
  if (!e1) return { ...res, error: 'no-level' };
  let rawLevel = 0;
  if (Array.isArray(e1.tiles) && e1.tiles.length > 0) {
    rawLevel = e1.tiles[0] & 0xf;
  } else if (e1.data && typeof e1.data === 'object') {
    const ht = (e1.data as { hostteam?: { level?: number } }).hostteam;
    if (ht && typeof ht.level === 'number') rawLevel = ht.level;
  }
  const level = rawLevel === 1 ? 14 : rawLevel;
  if (level < 2 || level > 14) return { ...res, error: 'bad-level' };
  const ctx: RuleContext = { level, variantId: 'official' };

  // 座位：chair_id − 1
  const seatOf: Record<string, Seat> = {};
  for (const p of round.players ?? []) {
    if (p.uid !== undefined && typeof p.chair_id === 'number' && p.chair_id >= 1 && p.chair_id <= 4) {
      seatOf[p.uid] = (p.chair_id - 1) as Seat;
    }
  }
  if (Object.keys(seatOf).length !== 4) return { ...res, error: 'bad-players' };

  // 起手：event 2
  const hands: Card[][] = [[], [], [], []];
  const codeOf = new Map<string, number>();
  let seq = 0;
  let deals = 0;
  for (const e of evs) {
    if (e.event_id !== 2 || !Array.isArray(e.tiles)) continue;
    const seat = e.uid !== undefined ? seatOf[e.uid] : undefined;
    if (seat === undefined) return { ...res, error: 'bad-deal-uid' };
    for (const code of e.tiles) {
      const card = tileToCard(code, `kc${seq++}`);
      if (!card) return { ...res, error: 'bad-tile' };
      codeOf.set(card.id, code);
      hands[seat].push(card);
    }
    deals += 1;
  }
  if (deals !== 4 || hands.some((h) => h.length !== 27)) return { ...res, error: 'bad-deal' };

  // 贡 / 还贡：event 8 data[{from, tile, uid}]
  for (const e of evs) {
    if (e.event_id !== 8) continue;
    const data = e.data;
    if (!Array.isArray(data)) continue;
    for (const d of data as Array<{ from?: string; tile?: number; uid?: string }>) {
      const from = d.from !== undefined ? seatOf[d.from] : undefined;
      const to = d.uid !== undefined ? seatOf[d.uid] : undefined;
      if (from === undefined || to === undefined || typeof d.tile !== 'number') continue;
      const idx = hands[from].findIndex((c) => codeOf.get(c.id) === d.tile);
      if (idx < 0) return { ...res, error: 'tribute-card-missing' };
      const [card] = hands[from].splice(idx, 1);
      hands[to].push(card);
    }
  }

  // 回放出牌 / 过（照 flow.ts 语义：passCount / 一圈结束 / 出完 / 双上结束）
  let lastPlay: { seat: Seat; desc: ComboDesc; cards: readonly Card[] } | null = null;
  let passCount = 0;
  const finished: Seat[] = [];
  const played: Card[] = []; // S4 记牌：已打出的牌（公开）
  const history: PublicAction[] = []; // S5：公开逐手动作（与 aiViewOf 一致）
  let ended = false;

  for (const e of evs) {
    if (ended) break;
    if (e.event_id !== 3 && e.event_id !== 4) continue;
    const seat = e.uid !== undefined ? seatOf[e.uid] : undefined;
    if (seat === undefined) return { ...res, error: 'bad-uid' };
    const hand = hands[seat];
    if (hand.length === 0) return { ...res, error: 'finished-player-acted' };

    res.decisions += 1;
    const view: AiView = {
      seat,
      hand,
      lastPlay,
      handCounts: [hands[0].length, hands[1].length, hands[2].length, hands[3].length],
      finished: finished.slice(),
      played: played.slice(),
      history: history.slice(),
    };
    const cands = buildCandidates(view, ctx);
    const state = stateFeatures(view, ctx);

    if (e.event_id === 4) {
      history.push({ seat, kind: 'pass', cards: [], desc: null });
      if (!lastPlay) return { ...res, error: 'pass-when-leading' };
      const target = cands.findIndex((c) => c.pass);
      if (target >= 0) {
        res.samples.push({ state, feats: cands.map((c) => c.feat.slice()), target });
      } else {
        res.unmatched += 1;
      }
      passCount += 1;
      const active = hands.filter((h) => h.length > 0).length;
      const lastSeatActive = hands[lastPlay.seat].length > 0;
      const need = active - (lastSeatActive ? 1 : 0);
      if (passCount >= need) {
        lastPlay = null;
        passCount = 0;
      }
      continue;
    }

    // event 3：出牌
    if (!Array.isArray(e.tiles) || e.tiles.length === 0) return { ...res, error: 'empty-play' };
    const take = takeCardsByCodes(hand, e.tiles, codeOf);
    if (!take) return { ...res, error: 'play-not-in-hand' };
    const desc = identifyPlay(take.taken, ctx);
    if (!desc) return { ...res, error: 'illegal-play' };
    history.push({ seat, kind: 'play', cards: take.taken, desc });

    let target = -1;
    for (let i = 0; i < cands.length; i++) {
      const c = cands[i];
      if (c.pass || !c.option) continue;
      if (sameCardSet(take.taken, c.option.cards)) {
        target = i;
        break;
      }
    }
    if (target >= 0) {
      res.samples.push({ state, feats: cands.map((c) => c.feat.slice()), target });
    } else {
      res.unmatched += 1;
    }

    hands[seat] = take.rest;
    played.push(...take.taken);
    if (take.rest.length === 0) finished.push(seat);
    if (finished.length >= 3
      || (finished.length === 2 && teamOf(finished[0]) === teamOf(finished[1]))) {
      ended = true;
    }
    lastPlay = { seat, desc, cards: take.taken };
    passCount = 0;
  }

  return res;
}

// ── 读数据 ────────────────────────────────────────────────

export async function* readMatches(path: string): AsyncGenerator<KscbMatch> {
  const rl = createInterface({
    input: createReadStream(path).pipe(createGunzip()),
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    const s = line.trim();
    if (s) yield JSON.parse(s) as KscbMatch;
  }
}

function fmt(x: number): string {
  const v = Number(x.toFixed(5));
  return Object.is(v, -0) ? '0' : String(v);
}

function weightsToTs(w: LearnedWeights, meta: string): string {
  const lines: string[] = [];
  lines.push('// 学习型 AI 权重 —— 由 scripts/kscb-bc.ts（KSCB BC）或 scripts/train-learned.ts 生成，勿手改');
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

// ── 主流程 ────────────────────────────────────────────────

async function main(): Promise<void> {
  const matches = Math.max(1, Math.floor(argNum('matches', 150)));
  const epochs = Math.max(1, Math.floor(argNum('epochs', 1)));
  const batch = Math.max(1, Math.floor(argNum('batch', 4)));
  const lr = argNum('lr', 0.003);
  const seed = Math.floor(argNum('seed', 1));
  const outPath = resolve(process.cwd(), argStr('out', 'src/game/learnedWeights.ts'));
  const datasetPath = fileURLToPath(new URL('../../../../raw/datasets/guandan_matches.jsonl.gz', import.meta.url));
  const hiddenArg = Math.max(1, Math.floor(argNum('hidden', HIDDEN_DIM)));

  let w: LearnedWeights;
  if (argStr('init', 'random') === 'current') {
    w = LEARNED_WEIGHTS;
  } else {
    w = initLearnedWeights(hiddenArg, VALUE_HIDDEN, INPUT_DIM, STATE_DIM, (seed ^ 0x5bd1e995) >>> 0);
  }
  if (w.inputDim !== INPUT_DIM || w.stateDim !== STATE_DIM) {
    throw new Error(`权重维度 ${w.inputDim}/${w.stateDim} 与常量 ${INPUT_DIM}/${STATE_DIM} 不符`);
  }
  const hidden = w.hidden;
  const valueHidden = w.valueHidden;
  const adam = new Adam(lr, weightCount(hidden, valueHidden, INPUT_DIM, STATE_DIM));
  const t0 = Date.now();
  console.log(`KSCB BC: matches=${matches} epochs=${epochs} batch=${batch} lr=${lr} hidden=${hidden}`);

  let totalDecisions = 0;
  let totalSamples = 0;
  let totalUnmatched = 0;
  let totalRounds = 0;
  const errors = new Map<string, number>();

  for (let epoch = 1; epoch <= epochs; epoch++) {
    let seen = 0;
    let batchMatches = 0;
    let batchSamples = 0;
    let grads = zeroGrads(w);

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
      adam.step(flat, gflat);
      w = unflattenWeights(flat, hidden, valueHidden, INPUT_DIM, STATE_DIM);
      grads = zeroGrads(w);
      batchMatches = 0;
      batchSamples = 0;
    };

    for await (const m of readMatches(datasetPath)) {
      if (seen >= matches) break;
      seen += 1;
      for (const round of m.rounds ?? []) {
        totalRounds += 1;
        const r = replayRound(round);
        if (r.error) {
          errors.set(r.error, (errors.get(r.error) ?? 0) + 1);
          continue;
        }
        totalDecisions += r.decisions;
        totalUnmatched += r.unmatched;
        for (const s of r.samples) {
          accumulatePolicyGrad(w, grads, s.state, s.feats, s.target, 1);
          batchSamples += 1;
          totalSamples += 1;
        }
      }
      batchMatches += 1;
      if (batchMatches >= batch) flush();
      if (seen % 25 === 0) {
        const sec = ((Date.now() - t0) / 1000).toFixed(0);
        console.log(
          `[epoch ${epoch}] matches=${seen}/${matches} rounds=${totalRounds} decisions=${totalDecisions} `
          + `samples=${totalSamples} hit=${totalDecisions ? ((totalSamples / totalDecisions) * 100).toFixed(1) : '0'}% `
          + `| ${sec}s`,
        );
      }
    }
    flush();
  }

  const sec = (Date.now() - t0) / 1000;
  const meta = `kscb-bc matches=${matches} epochs=${epochs} batch=${batch} lr=${lr} seed=${seed} hidden=${hidden} `
    + `rounds=${totalRounds} decisions=${totalDecisions} samples=${totalSamples} time=${sec.toFixed(1)}s`;
  writeFileSync(outPath, weightsToTs(w, meta), 'utf8');
  console.log(`已写入 ${outPath}`);
  console.log(`decisions=${totalDecisions} samples=${totalSamples} (命中率 ${totalDecisions ? ((totalSamples / totalDecisions) * 100).toFixed(1) : '0'}%)`);
  console.log('round errors:', JSON.stringify([...errors.entries()]));
  console.log(meta);
}

// 直接运行（tsx scripts/kscb-bc.ts）时才执行 main；被 import 时不执行
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  void main();
}
