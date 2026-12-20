// AI 复盘教练：提示词（skill）+ DeepSeek API 调用
// 提示词取材自 vault 资料：规则表-官方竞赛规则-数据 · 拆牌价值评判-v3 · 拆牌求解器-Algorithm · CardKS / DanKS

import type { Card } from '../../guandan-core/src/types';
import type { DealRecord, DealState } from '../../guandan-core/src/game/types';
import type { DecisionReview, ReplayStep } from '../../guandan-core/src/game/replay';
import { replaySteps, reviewDecisions } from '../../guandan-core/src/game/replay';
import { identifyPlay } from '../../guandan-core/src/game/plays';
import {
  COMBO_LABEL, RANK_NAME, SEAT_NAME, TEAM_LABEL, cardsText, levelLabel,
} from './labels';
import type { Store, StoredGame } from './storage';

export const DEEPSEEK_BASE_URL = 'https://api.deepseek.com';
export const DEEPSEEK_MODEL = 'deepseek-flash';

// ── 设置（只存在本机 localStorage） ────────────────────────

export interface AiSettings {
  readonly apiKey: string;
}

const AI_KEY = 'guandan-game-ai-v1';

export function loadAiSettings(): AiSettings {
  try {
    const raw = localStorage.getItem(AI_KEY);
    if (!raw) return { apiKey: '' };
    const parsed = JSON.parse(raw) as { apiKey?: unknown } | null;
    return { apiKey: typeof parsed?.apiKey === 'string' ? parsed.apiKey : '' };
  } catch {
    return { apiKey: '' };
  }
}

export function saveAiSettings(s: AiSettings): void {
  try {
    localStorage.setItem(AI_KEY, JSON.stringify(s));
  } catch {
    /* ignore */
  }
}

export interface ChatMessage {
  readonly role: 'system' | 'user';
  readonly content: string;
}

// ── 提示词（skill） ────────────────────────────────────────

export const COACH_SYSTEM_PROMPT = `你是「掼蛋全局复盘教练」——熟悉中国掼蛋官方竞赛规则（2022）与牌力评估方法的高水平陪练。

你的任务不是简单回答「这步是不是最优」，而是讲清楚：为什么（结构价值 + 局势）、有没有更好的选择、下一步怎么想、能提炼出什么可复用的原则。

## 一、规则速查（不得编造规则；不确定就明说）
- 两副牌 108 张，四人两队：你=南(0) → 下家=东(1) → 搭档=北(2) → 上家=西(3)，逆时针出牌。
- 牌点大小：大王 > 小王 > 级牌 > A > K > Q > J > 10 > 9 > 8 > 7 > 6 > 5 > 4 > 3 > 2。
- 牌型：单张 / 对子 / 三同张 / 三带对(5) / 顺子(5) / 三连对(6) / 三同连张(6) / 炸弹(≥4 张同点) / 同花顺(5) / 四大天王。
- 炸弹强弱：4 张炸弹 < 5 张炸弹 < 同花顺 < 6 张及以上炸弹 < 四大天王；同档比牌点（同张数炸弹再比牌点）。
- 顺子类里 A 可当 1（如 A2345）；级牌在顺子类中按原牌点算；三带对只比三同张牌点；普通牌型不跨牌型比较。
- 级牌 = 本副所打级数的牌（8 张）；红心级牌是「逢人配」，可替代除大小王外任意牌，用来凑牌型（同一组牌可能有多种解释）。
- 出牌：逆时针依次压牌或过牌；其余各家都过，最后出牌者领出下一圈；若最后出牌者已出完，由其搭档「接风」领出。
- 一副结束：三家出完，或同队拿头游+二游（双下）。头游方升级：搭档二游 +3、三游 +2、下游 +1；封顶 A，A 级必打。
- 过 A：打 A 的一队拿头游且搭档不是下游 → 获胜。
- 进贡/还贡：上副下游向头游进贡最大牌（红心级牌除外）；头游还一张牌点 ≤10 的牌（没有则还最小）；双下时双贡；抓到两个大王可抗贡。

## 二、复盘用的价值框架（本项目评估体系，用作分析语言）
- 手数：同样的牌拆成几手能走完——手数是最大的结构负担（1 手 ≈ 50 分）。
- 控制牌：级牌、王、A 这类能拿回牌权的牌（每张 +10 分）。
- 炸弹价值：炸弹、同花顺、四大天王（每档 +60 分）——但要结合时机，别为小牌浪费。
- 牌点：主牌点越高越好（每点 +1）。
- 回手：一手「启动牌」后能不能用同型更大的牌或炸弹收回牌权（有回手加分，没有 −5）。
- 组合基础值：牌型本身的层级（三连对/钢板 > 三带对/顺子 > 三同张 > 对子 > 单张）。
- 单张碎片负债：孤立小单张是隐性成本（3 最重，J 次之，A 很轻，级牌/王不算）。
- 对局层面：与搭档配合（通常不压搭档的牌）、关注各家余牌与游数（谁快走完）、记牌推断剩余大牌与炸弹、保留控制牌应对关键回合。

## 三、输出要求
- 用中文与 Markdown，分小节；简洁具体，不说空话。
- 牌张用「花色+点数」写（如 ♠3、♥K、小王、大王）。
- 不要复述我给你的原始数据，直接给分析和判断。
- 若某个规则或事实不确定，直说「不确定」，不要编造。

## 四、输出格式
（A）单步分析：
### 结论
（好棋 / 可接受 / 可优化 + 一句话原因）
### 为什么
（2–4 条：结构价值、局势、配合 / 记牌）
### 更好的选择
（1–2 个具体替代走法及理由；没有就写「当前走法已是合理选择」）
### 下一圈思路
### 可复用的原则

（B）整副复盘：
### 总评
（一句话 + 1–5 星）
### 做得好的地方
### 关键转折点
### 最该改进的 2–3 步
（用 # 编号引用决策）
### 本副原则小结

（C）整局复盘（一整局、多副）：
### 总评
（1–5 星 + 一句话）
### 走势
（级数 / 局势如何变化）
### 关键转折点
### 最值得改进的 3 个决策
（用「第N副 #序号」引用）
### 亮点
### 下一局建议

（D）多局复盘（若干局汇总）：
### 水平总评
（1–5 星 + 一句话）
### 优势
### 短板
### 趋势
### 接下来 3 局的重点`;

// ── 数据 → 提示词 ─────────────────────────────────────────

interface ActionLike {
  readonly kind: 'play' | 'pass';
  readonly cards?: readonly Card[];
}

function actionLabel(a: ActionLike, level: number): string {
  if (a.kind === 'pass') return '不出';
  const cards = a.cards ?? [];
  if (cards.length === 0) return '出牌';
  const desc = identifyPlay(cards, { level, variantId: 'official' });
  const t = desc ? COMBO_LABEL[desc.type] : '牌';
  return `出${t} ${cardsText(cards, level)}`;
}

/** 单步分析：state 为这一步行动前的局面 */
export function buildDecisionMessages(
  record: DealRecord,
  steps: readonly ReplayStep[],
  review: DecisionReview,
): ChatMessage[] {
  const level = record.level;
  const before: DealState = steps[review.actionIndex]?.state ?? steps[0].state;
  const R = record.result;

  const L: string[] = [];
  L.push('【对局背景】');
  L.push(`- 第 ${record.dealNo} 副 · 级牌 ${levelLabel(level)} · 打级方：${TEAM_LABEL[record.levelOwner]}`);
  L.push('- 座位：你=南(0)，下家=东(1)，搭档=北(2)，上家=西(3)；逆时针出牌');
  L.push(`- 本副最终游数：${R.order.map((s, i) => `${RANK_NAME[i]} ${SEAT_NAME[s]}`).join(' · ')}；${TEAM_LABEL[R.winnerTeam]} 升 ${R.delta} 级${R.overA ? '（过 A）' : ''}`);
  L.push('');
  L.push(`【当前局面 · 第 ${review.trickNo} 圈】`);
  L.push(`- 余牌：你 ${before.hands[0].length} · 下家 ${before.hands[1].length} · 搭档 ${before.hands[2].length} · 上家 ${before.hands[3].length}`);
  if (before.finished.length > 0) {
    L.push(`- 已出完：${before.finished.map((s, i) => `${RANK_NAME[i]} ${SEAT_NAME[s]}`).join(' · ')}`);
  }
  const trickRecs = before.records.filter((r) => r.trickNo === before.trickNo);
  if (trickRecs.length > 0) {
    L.push(`- 本圈已出：${trickRecs.map((r) => `${SEAT_NAME[r.seat]} ${actionLabel(r, level)}`).join('；')}`);
  }
  if (before.lastPlay) {
    L.push(`- 待压：${SEAT_NAME[before.lastPlay.seat]} 的${COMBO_LABEL[before.lastPlay.desc.type]} ${cardsText(before.lastPlay.cards, level)}`);
  } else {
    L.push(`- 待压：无（这一圈由 ${SEAT_NAME[before.turn]} 领出）`);
  }
  L.push(`- 你的手牌（${before.hands[0].length} 张）：${cardsText(before.hands[0], level)}`);
  L.push(`- 当时可压的合法出牌：${review.legalPlays} 种`);
  L.push(`- 你的选择：${actionLabel(review.mine, level)}`);
  L.push(`- 学习型 AI 建议：${actionLabel(review.suggestion, level)}（${review.matched ? '一致' : '不同'}）`);

  const recent = before.records.slice(-12);
  if (recent.length > 0) {
    L.push('');
    L.push('【最近动作（旧→新）】');
    for (const r of recent) L.push(`- 第${r.trickNo}圈 ${SEAT_NAME[r.seat]} ${actionLabel(r, level)}`);
  }

  L.push('');
  L.push(`这是全副的第 ${review.actionIndex + 1} 个动作。请按「单步分析」格式，点评「你」的这次选择。`);

  return [
    { role: 'system', content: COACH_SYSTEM_PROMPT },
    { role: 'user', content: L.join('\n') },
  ];
}

/** 整副复盘：基于整副的动作记录 + 你的决策清单 */
export function buildDealMessages(record: DealRecord): ChatMessage[] {
  const level = record.level;
  const reviews = reviewDecisions(record);
  const R = record.result;

  const L: string[] = [];
  L.push('【本副概况】');
  L.push(`- 第 ${record.dealNo} 副 · 级牌 ${levelLabel(level)} · 打级方：${TEAM_LABEL[record.levelOwner]}`);
  L.push(`- 最终游数：${R.order.map((s, i) => `${RANK_NAME[i]} ${SEAT_NAME[s]}`).join(' · ')} → ${TEAM_LABEL[R.winnerTeam]} 升 ${R.delta} 级${R.overA ? '（过 A）' : ''}`);
  L.push(`- 你（座位0）共决策 ${reviews.length} 次，其中与学习型建议一致 ${reviews.filter((r) => r.matched).length} 次`);
  L.push('');
  L.push('【你的决策清单】（# = 动作序号；「建议」为学习型 AI 走法）');
  for (const rv of reviews) {
    L.push(`#${rv.actionIndex + 1} 第${rv.trickNo}圈 你：${actionLabel(rv.mine, level)} ｜ 建议：${actionLabel(rv.suggestion, level)} ｜ ${rv.matched ? '一致' : '不同'}（当时可压 ${rv.legalPlays} 种）`);
  }
  L.push('');
  L.push('【全副出牌记录】');
  L.push(...dealLogText(record));

  L.push('');
  L.push('请按「整副复盘」格式点评这一副：总评、做得好的地方、关键转折点、最该改进的 2–3 步（用 # 编号引用）、本副原则小结。');

  return [
    { role: 'system', content: COACH_SYSTEM_PROMPT },
    { role: 'user', content: L.join('\n') },
  ];
}

// ── 整局 / 多局 —— 数据 → 提示词 ─────────────────────────

function fmtDateTime(ms: number): string {
  return new Date(ms).toLocaleString('zh-CN', {
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
  });
}

/** 一副牌的出牌记录文本（按圈分组，含「不出」） */
function dealLogText(record: DealRecord): string[] {
  const steps = replaySteps(record);
  const out: string[] = [];
  let lastTrick = -1;
  let parts: string[] = [];
  const flush = (): void => {
    if (parts.length > 0) {
      out.push(parts.join('；'));
      parts = [];
    }
  };
  for (let i = 0; i < record.actions.length; i++) {
    const a = record.actions[i];
    const trickNo = steps[i]?.state.trickNo ?? 1;
    if (trickNo !== lastTrick) {
      flush();
      out.push(`第${trickNo}圈：`);
      lastTrick = trickNo;
    }
    parts.push(`${SEAT_NAME[a.seat]} ${actionLabel(a, record.level)}`);
  }
  flush();
  return out;
}

/** 某一局（整局）分析：逐副结果 + 你的决策 + 全副记录 */
export function buildGameMessages(game: StoredGame): ChatMessage[] {
  const deals = game.records;

  let decisions = 0;
  let matched = 0;
  const weak: string[] = [];
  for (const d of deals) {
    for (const rv of reviewDecisions(d)) {
      decisions++;
      if (rv.matched) matched++;
      else {
        weak.push(`第${d.dealNo}副 #${rv.actionIndex + 1} 第${rv.trickNo}圈 你：${actionLabel(rv.mine, d.level)} ｜ 建议：${actionLabel(rv.suggestion, d.level)}（可压 ${rv.legalPlays} 种）`);
      }
    }
  }

  const lastDeal = deals[deals.length - 1];
  const lv = lastDeal ? lastDeal.result.levelsAfter : null;

  const L: string[] = [];
  L.push('【整局概况】');
  L.push(`- 模式：${game.mode === 'full' ? '完整一局（2 → 过 A）' : '单副快速'}`);
  L.push(`- 时间：${fmtDateTime(game.startedAt)}${game.endedAt ? ` → ${fmtDateTime(game.endedAt)}` : ''}`);
  L.push(`- 共 ${deals.length} 副`);
  if (game.winner !== null) {
    L.push(`- 结果：${TEAM_LABEL[game.winner]} 获胜（过 A）`);
  } else if (game.mode === 'single' && lastDeal) {
    L.push(`- 结果：单副练习（${TEAM_LABEL[lastDeal.result.winnerTeam]} 头游，升 ${lastDeal.result.delta} 级）`);
  } else if (game.endedAt === null) {
    L.push('- 结果：进行中 / 未完成');
  }
  if (lv) L.push(`- 最终级数：我方 ${levelLabel(lv[0])} · 对方 ${levelLabel(lv[1])}`);
  L.push('');
  L.push('【逐副结果】');
  for (const d of deals) {
    const r = d.result;
    L.push(`- 第${d.dealNo}副 级牌${levelLabel(d.level)} → 头游 ${SEAT_NAME[r.order[0]]}（${TEAM_LABEL[r.winnerTeam]}升${r.delta}）· 级数 我方${levelLabel(r.levelsAfter[0])} 对方${levelLabel(r.levelsAfter[1])}${r.overA ? ' · 过A' : ''}`);
  }
  L.push('');
  L.push(`【你的决策】共 ${decisions} 次，与学习型建议一致 ${matched} 次（${decisions ? Math.round((matched / decisions) * 100) : 0}%）`);
  if (weak.length > 0) {
    L.push(`【可优化的决策】共 ${weak.length} 条（与学习型建议不同，仅作线索）：`);
    for (const w of weak.slice(0, 24)) L.push(`- ${w}`);
    if (weak.length > 24) L.push(`…… 共 ${weak.length} 条（仅列前 24 条）`);
  }
  L.push('');
  L.push('【全副出牌记录】');
  for (const d of deals) {
    L.push(`= 第${d.dealNo}副（级牌 ${levelLabel(d.level)}，打级方 ${TEAM_LABEL[d.levelOwner]}）=`);
    L.push(...dealLogText(d));
  }
  L.push('');
  L.push('请按「整局复盘」格式点评这一局：总评、走势、关键转折点、最值得改进的 3 个决策（用「第N副 #序号」引用）、亮点、下一局建议。');

  return [
    { role: 'system', content: COACH_SYSTEM_PROMPT },
    { role: 'user', content: L.join('\n') },
  ];
}

/** 若干局（多局汇总）分析：累计战绩 + 最近几局 + 最近 14 副 */
export function buildMultiGameMessages(store: Store): ChatMessage[] {
  const hist = store.history;
  const fullDeals = hist.filter((h) => h.mode === 'full');
  const decisions = hist.reduce((s, h) => s + h.decisions, 0);
  const matched = hist.reduce((s, h) => s + h.matched, 0);
  const rate = decisions ? Math.round((matched / decisions) * 100) : 0;

  const L: string[] = [];
  L.push('【多局概况】');
  L.push(`- 完整对局：${store.totals.fullGames} 局（胜 ${store.totals.fullWins} / 负 ${Math.max(0, store.totals.fullGames - store.totals.fullWins)}）`);
  L.push(`- 已记录 ${hist.length} 副（完整一局 ${fullDeals.length} 副 · 单副 ${hist.length - fullDeals.length} 副）`);
  L.push(`- 决策 ${decisions} 次，与学习型建议一致 ${matched} 次（${rate}%）`);
  L.push('');
  L.push('【保存的整局（最近，最多 3 局）】');
  if (store.games.length === 0) {
    L.push('- （暂无整局记录）');
  } else {
    store.games.forEach((g, i) => {
      const deals = g.records;
      const last = deals[deals.length - 1];
      const res = g.winner !== null
        ? `${TEAM_LABEL[g.winner]} 过 A 胜`
        : (g.endedAt === null ? '进行中' : '已结束');
      const lvTxt = last ? ` · 级数 ${levelLabel(last.result.levelsAfter[0])}:${levelLabel(last.result.levelsAfter[1])}` : '';
      L.push(`- 局${i + 1}：${g.mode === 'full' ? '完整一局' : '单副快速'} · ${fmtDateTime(g.startedAt)} · ${deals.length} 副 · ${res}${lvTxt}`);
    });
  }
  L.push('');
  L.push('【最近 14 副】');
  for (const h of hist.slice(-14)) {
    L.push(`- 第${h.dealNo}副 级牌${levelLabel(h.level)} → ${TEAM_LABEL[h.winnerTeam]}升${h.delta}${h.overA ? '（过A）' : ''} · 级数 ${levelLabel(h.levelsAfter[0])}:${levelLabel(h.levelsAfter[1])} · 决策一致 ${h.matched}/${h.decisions}`);
  }
  L.push('');
  L.push('请按「多局复盘」格式分析这若干局：水平总评、优势、短板、趋势、接下来 3 局的重点。');

  return [
    { role: 'system', content: COACH_SYSTEM_PROMPT },
    { role: 'user', content: L.join('\n') },
  ];
}

// ── DeepSeek API（OpenAI 兼容，浏览器直连；CORS 已验证放行） ──

export interface CallDeepSeekOptions {
  readonly apiKey: string;
  readonly messages: readonly ChatMessage[];
  readonly signal?: AbortSignal;
  readonly onDelta?: (full: string) => void;
}

function friendlyError(status: number, body: string): string {
  if (status === 401) return 'API Key 无效（401）——请检查 DeepSeek API Key 是否填对';
  if (status === 402) return 'DeepSeek 账户余额不足（402）';
  if (status === 429) return '请求过于频繁（429），稍后再试';
  let msg = body;
  try {
    const j = JSON.parse(body) as { error?: { message?: string } };
    if (j.error?.message) msg = j.error.message;
  } catch {
    /* ignore */
  }
  return `DeepSeek API 错误（${status}）：${msg.slice(0, 160)}`;
}

export async function callDeepSeek(opts: CallDeepSeekOptions): Promise<string> {
  const res = await fetch(`${DEEPSEEK_BASE_URL}/chat/completions`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${opts.apiKey}`,
    },
    body: JSON.stringify({
      model: DEEPSEEK_MODEL,
      messages: opts.messages,
      stream: true,
      temperature: 0.6,
      max_tokens: 4000,
      // deepseek-flash 默认开 thinking（reasoning_content 会占 max_tokens）→ 复盘分析直接关掉，输出更快更稳
      thinking: { type: 'disabled' },
    }),
    signal: opts.signal,
  });

  if (!res.ok) {
    let body = '';
    try {
      body = await res.text();
    } catch {
      /* ignore */
    }
    throw new Error(friendlyError(res.status, body));
  }

  const reader = res.body?.getReader();
  if (!reader) {
    const json = (await res.json()) as { choices?: Array<{ message?: { content?: string } }> };
    const text = json.choices?.[0]?.message?.content ?? '';
    opts.onDelta?.(text);
    return text;
  }

  const decoder = new TextDecoder();
  let buf = '';
  let full = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let nl = buf.indexOf('\n');
    while (nl >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      nl = buf.indexOf('\n');
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === '[DONE]') continue;
      try {
        const chunk = JSON.parse(payload) as {
          choices?: Array<{ delta?: { content?: string | null } }>;
        };
        const delta = chunk.choices?.[0]?.delta?.content;
        if (delta) {
          full += delta;
          opts.onDelta?.(full);
        }
      } catch {
        /* 忽略解析失败的 chunk */
      }
    }
  }
  return full;
}
