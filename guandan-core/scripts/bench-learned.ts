// 学习型 AI 评测：同 seed 单副对拍（学习型队 vs 启发式队）
//
// 用法：npm run ai:bench -- [--deals 400] [--seed 900000]
// 配置：
//   A 对照 全启发式（看座位/先手偏差）
//   B 实验 席位 1,3 学习型 vs 席位 0,2 启发式
//   C 镜像 席位 0,2 学习型 vs 席位 1,3 启发式
// 指标：焦点队「头游率」与「平均升级分」（+delta 赢 / −delta 输）

import type { RuleContext } from '../src/types';
import { newGame, applyGameAction } from '../src/game/game';
import { aiViewOf } from '../src/game/aiView';
import { suggestAction } from '../src/game/ai';
import { learnedAction, K_CANDIDATES } from '../src/game/aiLearned';
import { mixSeed } from '../src/game/rng';
import type { AiPolicy, TeamId } from '../src/game/types';

function argNum(name: string, def: number): number {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0 || i + 1 >= process.argv.length) return def;
  const v = Number(process.argv[i + 1]);
  return Number.isFinite(v) ? v : def;
}

function playDeal(seed: number, policies: readonly AiPolicy[]): { winnerTeam: TeamId; delta: number } {
  let g = newGame({ mode: 'single', seed });
  let guard = 0;
  while (g.phase === 'playing' && guard < 50000) {
    guard += 1;
    const deal = g.deal!;
    const ctx: RuleContext = { level: deal.level, variantId: 'official' };
    const view = aiViewOf(deal, deal.turn);
    const act = policies[deal.turn] === 'learned'
      ? learnedAction(view, ctx)
      : suggestAction(view, ctx);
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

function run(deals: number, seedBase: number, policies: readonly AiPolicy[], focus: TeamId): Tally {
  let wins = 0;
  let signed = 0;
  for (let i = 0; i < deals; i++) {
    const r = playDeal(mixSeed(seedBase, i + 1), policies);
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

function main(): void {
  const deals = Math.max(1, Math.floor(argNum('deals', 400)));
  const seedBase = Math.floor(argNum('seed', 900000));

  const H: AiPolicy = 'heuristic';
  const L: AiPolicy = 'learned';

  const a = run(deals, seedBase, [H, H, H, H], 1);
  const b = run(deals, seedBase, [H, L, H, L], 1); // 学习型 = 队 1
  const c = run(deals, seedBase, [L, H, L, H], 0); // 学习型 = 队 0

  const lw = b.wins + c.wins;
  const ln = b.n + c.n;
  const lsigned = b.signed + c.signed;
  const se = Math.sqrt(0.25 / ln) * 100;

  console.log('== 学习型 AI 评测（单副自对拍）==');
  console.log(`deals=${deals} · seed=${seedBase} · K=${K_CANDIDATES} · 权重 learnedWeights.ts`);
  console.log(line('A 对照 全启发式（焦点 1,3）', a));
  console.log(line('B 实验 学习型(1,3) vs 启发式(0,2)', b));
  console.log(line('C 镜像 学习型(0,2) vs 启发式(1,3)', c));
  console.log(line('B+C 合并 学习型 vs 启发式', { wins: lw, n: ln, signed: lsigned }));
  console.log(`（合并头游率 1σ ≈ ±${se.toFixed(2)}pt；n=${ln}）`);
}

main();
