// 学习型 AI 评测：同 seed 单副对拍（学习型队 vs 启发式队 / 新权重 vs 旧权重快照）
//
// 用法：npm run ai:bench -- [--deals 1600] [--seed 900000] [--old snapshots/r2-s6.json]
// 配置：
//   A 对照 全启发式（看座位/先手偏差）
//   B 实验 席位 1,3 学习型 vs 席位 0,2 启发式
//   C 镜像 席位 0,2 学习型 vs 席位 1,3 启发式
//   互拍（--old）：D 新(1,3) vs 旧(0,2) · E 新(0,2) vs 旧(1,3) · 合并头游率 = 新 vs 旧
// 指标：焦点队「头游率」与「平均升级分」（+delta 赢 / −delta 输）

import { resolve } from 'node:path';
import type { RuleContext } from '../src/types';
import { newGame, applyGameAction } from '../src/game/game';
import { aiViewOf } from '../src/game/aiView';
import { suggestAction } from '../src/game/ai';
import { learnedAction, K_CANDIDATES, type LearnedPolicy } from '../src/game/aiLearned';
import { learnedActionPimc } from '../src/game/aiPimc';
import type { AiAction } from '../src/game/ai';
import { LEARNED_WEIGHTS } from '../src/game/learnedWeights';
import { mixSeed } from '../src/game/rng';
import type { AiPolicy, TeamId } from '../src/game/types';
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

/** 席位策略：字符串 = 内置策略（heuristic / learned=当前 learnedWeights.ts）；对象 = 指定策略权重 */
type SeatPolicy = AiPolicy | LearnedPolicy;

function playDeal(seed: number, policies: readonly SeatPolicy[], pimc: boolean): { winnerTeam: TeamId; delta: number } {
  let g = newGame({ mode: 'single', seed });
  let guard = 0;
  while (g.phase === 'playing' && guard < 50000) {
    guard += 1;
    const deal = g.deal!;
    const ctx: RuleContext = { level: deal.level, variantId: 'official' };
    const view = aiViewOf(deal, deal.turn);
    const pol = policies[deal.turn];
    let act: AiAction;
    if (typeof pol === 'string') {
      if (pol === 'learned') act = pimc ? learnedActionPimc(view, ctx) : learnedAction(view, ctx);
      else act = suggestAction(view, ctx);
    } else {
      act = pimc ? learnedActionPimc(view, ctx, pol) : learnedAction(view, ctx, pol);
    }
    const res = applyGameAction(g, act);
    if (res.error) throw new Error(`bench 模拟出错: ${res.error}`);
    g = res.game;
  }
  const r = g.result!;
  return { winnerTeam: r.winnerTeam, delta: r.delta };
}

interface Tally {
  readonly wins: number;
  readonly n: number;
  readonly signed: number; // Σ 焦点队视角：赢 +delta / 输 −delta
}

function run(
  deals: number,
  seedBase: number,
  policies: readonly SeatPolicy[],
  focus: TeamId,
  pimc: boolean,
): Tally {
  let wins = 0;
  let signed = 0;
  for (let i = 0; i < deals; i++) {
    const r = playDeal(mixSeed(seedBase, i + 1), policies, pimc);
    if (r.winnerTeam === focus) {
      wins += 1;
      signed += r.delta;
    } else {
      signed -= r.delta;
    }
  }
  return { wins, n: deals, signed };
}

function line(label: string, t: Tally): string {
  const rate = (t.wins / t.n) * 100;
  const avg = t.signed / t.n;
  return `${label.padEnd(30)} 头游率 ${rate.toFixed(2).padStart(6)}% · 平均升级分 ${avg >= 0 ? '+' : ''}${avg.toFixed(3)}`;
}

function seOf(n: number): number {
  return Math.sqrt(0.25 / n) * 100;
}

function main(): void {
  const deals = Math.max(1, Math.floor(argNum('deals', 1600)));
  const seedBase = Math.floor(argNum('seed', 900000));
  const oldPath = argStr('old', '');
  const pimc = process.argv.includes('--pimc'); // R4-S3：PIMC 残局搜索开关

  const H: AiPolicy = 'heuristic';
  const L: AiPolicy = 'learned';

  const a = run(deals, seedBase, [H, H, H, H], 1, false);
  const b = run(deals, seedBase, [H, L, H, L], 1, pimc); // 学习型 = 队 1
  const c = run(deals, seedBase, [L, H, L, H], 0, pimc); // 学习型 = 队 0

  const lw = b.wins + c.wins;
  const ln = b.n + c.n;
  const lsigned = b.signed + c.signed;

  console.log('== 学习型 AI 评测（单副自对拍）==');
  console.log(`deals=${deals} · seed=${seedBase} · K=${K_CANDIDATES} · 权重 learnedWeights.ts${pimc ? ' · pimc=on' : ''}`);
  console.log(line('A 对照 全启发式（焦点 1,3）', a));
  console.log(line('B 实验 学习型(1,3) vs 启发式(0,2)', b));
  console.log(line('C 镜像 学习型(0,2) vs 启发式(1,3)', c));
  console.log(line('B+C 合并 学习型 vs 启发式', { wins: lw, n: ln, signed: lsigned }));
  console.log(`（合并头游率 1σ ≈ ±${seOf(ln).toFixed(2)}pt；n=${ln}）`);

  if (oldPath) {
    const oldW = loadPolicyJson(resolve(process.cwd(), oldPath));
    const newW: LearnedPolicy = LEARNED_WEIGHTS;
    const d = run(deals, seedBase, [oldW, newW, oldW, newW], 1, pimc); // 新 = 队 1
    const e = run(deals, seedBase, [newW, oldW, newW, oldW], 0, pimc); // 新 = 队 0
    const merged = { wins: d.wins + e.wins, n: d.n + e.n, signed: d.signed + e.signed };
    console.log('');
    console.log('== 学习型 AI 互拍（新 learnedWeights.ts vs 旧快照）==');
    console.log(`deals=${deals} · seed=${seedBase} · old=${oldPath}`);
    console.log(line('D 实验 新(1,3) vs 旧(0,2)', d));
    console.log(line('E 镜像 新(0,2) vs 旧(1,3)', e));
    console.log(line('D+E 合并 新 vs 旧', merged));
    console.log(`（合并头游率 1σ ≈ ±${seOf(merged.n).toFixed(2)}pt；n=${merged.n}）`);
  }
}

main();
