import type { AttemptRecord } from './storage';

export const ERROR_LABEL: Record<string, string> = {
  'uncovered-card': '漏牌',
  'duplicate-card': '重复归组',
  'unknown-card': '未知牌',
  'invalid-combo': '牌型非法',
  suboptimal: '多拆了手数',
  'low-value': '手数最优但价值低',
};

export interface AttemptSummary {
  total: number;
  valid: number;
  invalid: number;
  optimal: number;
  optimalRate: number;
  avgGap: number;
  avgTimeMs: number;
  streak: number;
  bestStreak: number;
  last: AttemptRecord[];
  topErrors: Array<{ tag: string; count: number }>;
}

export function summarize(attempts: AttemptRecord[]): AttemptSummary {
  const total = attempts.length;
  const validList = attempts.filter((a) => a.valid);
  const optimal = attempts.filter((a) => a.isOptimal).length;
  const optimalRate = validList.length ? Math.round((optimal / validList.length) * 100) : 0;
  const avgGap = validList.length ? validList.reduce((s, a) => s + a.gap, 0) / validList.length : 0;
  const avgTimeMs = total ? attempts.reduce((s, a) => s + a.elapsedMs, 0) / total : 0;

  let streak = 0;
  for (let i = attempts.length - 1; i >= 0; i--) {
    if (attempts[i].isOptimal) streak++;
    else break;
  }
  let bestStreak = 0;
  let cur = 0;
  for (const a of attempts) {
    if (a.isOptimal) { cur++; if (cur > bestStreak) bestStreak = cur; }
    else cur = 0;
  }

  const errCount = new Map<string, number>();
  for (const a of attempts) for (const t of a.errorTags) errCount.set(t, (errCount.get(t) ?? 0) + 1);
  const topErrors = [...errCount.entries()]
    .sort((x, y) => y[1] - x[1])
    .slice(0, 3)
    .map(([tag, count]) => ({ tag, count }));

  return {
    total,
    valid: validList.length,
    invalid: total - validList.length,
    optimal,
    optimalRate,
    avgGap,
    avgTimeMs,
    streak,
    bestStreak,
    last: attempts.slice(-12),
    topErrors,
  };
}

export interface ComboEvalStat {
  type: string;
  total: number;
  ok: number;
}

/** 跨多个局面累计：我的每一手（按牌型）是否落在最优解里 */
export function summarizeComboEval(attempts: AttemptRecord[]): ComboEvalStat[] {
  const map = new Map<string, { total: number; ok: number }>();
  for (const a of attempts) {
    if (!a.comboEvals) continue;
    for (const e of a.comboEvals) {
      const cur = map.get(e.type) ?? { total: 0, ok: 0 };
      cur.total += 1;
      if (e.inOptimal) cur.ok += 1;
      map.set(e.type, cur);
    }
  }
  return [...map.entries()]
    .map(([type, v]) => ({ type, total: v.total, ok: v.ok }))
    .sort((a, b) => b.total - a.total);
}

export function evaluate(s: AttemptSummary): { tone: 'empty' | 'great' | 'good' | 'warn'; title: string; body: string } {
  if (s.total === 0) {
    return { tone: 'empty', title: '还没开始', body: '完成第一道拆牌题后，这里会生成你的训练复盘。' };
  }
  if (s.valid === 0) {
    return { tone: 'warn', title: '先把牌归组', body: '还没有合法提交——先试着把全部手牌分成若干合法牌型再提交。' };
  }
  const rate = s.optimalRate;
  const gap = s.avgGap.toFixed(1);
  const streakPart = s.streak >= 2 ? ` 当前连续 ${s.streak} 题最优。` : '';
  if (rate >= 80) {
    return { tone: 'great', title: '手感在线', body: `最优率 ${rate}%，平均每题仅多拆 ${gap} 手。拆牌直觉很稳。${streakPart}` };
  }
  if (rate >= 40) {
    return { tone: 'good', title: '稳步提升', body: `最优率 ${rate}%，平均每题多拆 ${gap} 手。多看“参考最优解”的组合方式。${streakPart}` };
  }
  return { tone: 'warn', title: '先准后快', body: `最优率 ${rate}%，平均多拆 ${gap} 手。先找顺子、连对和炸弹，再补单牌。${streakPart}` };
}
