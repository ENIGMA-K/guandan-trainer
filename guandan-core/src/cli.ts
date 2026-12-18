import { parseHand } from './cards';
import { solve, describeCandidate } from './solver';
import { validateDecomposition, recognize } from './rule';
import type { Card, RuleContext } from './types';

function arg(name: string): string | undefined {
  const i = process.argv.indexOf(name);
  return i >= 0 ? process.argv[i + 1] : undefined;
}

const level = Number(arg('--level') ?? '2');
const handSpec = arg('--hand');
const groupsSpec = arg('--groups');

if (!handSpec) {
  console.log('用法: npm run cli -- --level 2 --hand "S3 H4 C5 D6 S7" [--groups "S3 H4 C5|D6|S7"]');
  process.exit(0);
}

const ctx: RuleContext = { level, variantId: 'official' };
const hand = parseHand(handSpec);

/** 把 --groups 里重新解析出的牌，按 (suit, rank) 绑定回 hand 中的真实 card 实例（保持 id 一致） */
function bindGroups(h: readonly Card[], specs: string[]): Card[][] {
  const pool = [...h];
  return specs.map((sp) =>
    parseHand(sp).map((c) => {
      const i = pool.findIndex((x) => x.suit === c.suit && x.rank === c.rank);
      if (i < 0) return c; // 不在手牌内 → 保留原牌，校验时会报 unknown-card
      const [hit] = pool.splice(i, 1);
      return hit;
    }),
  );
}

console.log(`手牌 ${hand.length} 张 · 级牌 ${level} · 变体 ${ctx.variantId}`);

if (groupsSpec) {
  const groups = bindGroups(hand, groupsSpec.split('|'));
  const errs = validateDecomposition(hand, groups, ctx);
  if (errs.length) {
    console.log(`提交校验：✗ ${errs.length} 个错误`);
    for (const e of errs) console.log(`  - [${e.code}] ${e.message}`);
  } else {
    console.log(`提交校验：✓ 合法分组，共 ${groups.length} 手`);
    for (const g of groups) console.log(`  - ${g.map((c) => `${c.suit}:${c.rank}`).join(' ')} → ${recognize(g, ctx).map((x) => x.type).join('/')}`);
  }
}

const res = solve(hand, ctx, { k: 5, timeoutMs: 5000 });
console.log(`\n最少手数: ${res.minHands}${res.truncated ? ' (truncated)' : ''}`);
console.log(`耗时 ${res.stats.elapsedMs}ms · nodes ${res.stats.nodes} · memoHits ${res.stats.memoHits}`);
res.solutions.slice(0, 5).forEach((sol, i) => {
  console.log(`解 ${i + 1}: ${sol.map(describeCandidate).join(' + ')}`);
});
