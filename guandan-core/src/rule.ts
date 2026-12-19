import type { Card, ComboDesc, ComboType, RuleContext, UsageCandidate, NonJokerSuit } from './types';
import { SUIT_ORDER } from './types';

// ── 常量 ──────────────────────────────────────────────
export const JOKER_SMALL = 15;
export const JOKER_BIG = 16;
export const JOKER_SMALL_IDX = 52;
export const JOKER_BIG_IDX = 53;
export const TYPE_COUNT = 54;
export const MAX_COMBO_SIZE = 10;

export const TYPE_ORDER: Record<ComboType, number> = {
  single: 1, pair: 2, triple: 3, 'full-house': 4,
  straight: 5, 'consecutive-pairs': 6, 'steel-plate': 7,
  bomb: 8, 'straight-flush': 9, 'joker-bomb': 10,
};

const SUIT_INDEX: Record<string, number> = { spade: 0, heart: 1, club: 2, diamond: 3 };

export function suitByIndex(i: number): NonJokerSuit {
  return SUIT_ORDER[i] as NonJokerSuit;
}

// ── 牌点派生序（官方规则） ─────────────────────────────
export function isWildCard(card: Card, ctx: RuleContext): boolean {
  return card.suit === 'heart' && card.rank === ctx.level;
}

/** priority: 大王 17 > 小王 16 > 级牌 15 > A 14 > K 13 > ... > 2 */
export function priorityOf(rank: number, level: number): number {
  if (rank === JOKER_SMALL) return 16;
  if (rank === JOKER_BIG) return 17;
  return rank === level ? 15 : rank;
}

/** 顺子类牌型：级牌在其中按原牌点（不作级牌提升） */
export function isSequenceType(t: ComboType): boolean {
  return t === 'straight' || t === 'consecutive-pairs' || t === 'steel-plate' || t === 'straight-flush';
}

/** 比较/价值用主牌点：顺子类用原牌点（A2345→5 仍最小），其余用 priorityOf（级牌 > A） */
export function rankStrengthOf(type: ComboType, keyRank: number, level: number): number {
  return isSequenceType(type) ? keyRank : priorityOf(keyRank, level);
}

export function rankOfIdx(i: number): number {
  if (i < 52) return (i % 13) + 2;
  return i === JOKER_SMALL_IDX ? JOKER_SMALL : JOKER_BIG;
}

export function emptyUse(): number[] {
  return new Array<number>(TYPE_COUNT).fill(0);
}

function addInto(target: number[], src: readonly number[]): void {
  for (let i = 0; i < TYPE_COUNT; i++) target[i] += src[i];
}

// ── 状态 ──────────────────────────────────────────────
export interface HandState {
  readonly counts: number[];   // 54 型计数（逢人配已抽出）
  readonly wilds: number;
}

export function stateFromCards(cards: readonly Card[], ctx: RuleContext): HandState {
  const counts = new Array<number>(TYPE_COUNT).fill(0);
  let wilds = 0;
  for (const c of cards) {
    if (c.suit === 'joker') {
      counts[c.rank === JOKER_SMALL ? JOKER_SMALL_IDX : JOKER_BIG_IDX] += 1;
    } else if (isWildCard(c, ctx)) {
      wilds += 1;
    } else {
      counts[SUIT_INDEX[c.suit] * 13 + (c.rank - 2)] += 1;
    }
  }
  return { counts, wilds };
}

export function sumCounts(s: HandState): number {
  let t = 0;
  for (const n of s.counts) t += n;
  return t;
}

export function totalCards(s: HandState): number {
  return sumCounts(s) + s.wilds;
}

export function stateKey(s: HandState): string {
  return String.fromCharCode(...s.counts, s.wilds);
}

export function subtractState(s: HandState, c: UsageCandidate): HandState {
  const counts = s.counts.slice();
  for (let i = 0; i < TYPE_COUNT; i++) if (c.use[i]) counts[i] -= c.use[i];
  return { counts, wilds: s.wilds - c.wildUse };
}

export function firstNonZeroIdx(s: HandState): number {
  for (let i = 0; i < TYPE_COUNT; i++) if (s.counts[i] > 0) return i;
  return -1;
}

// ── 顺子类窗口（A 可当 1） ─────────────────────────────
export interface SeqWindow { readonly ranks: readonly number[]; readonly top: number; }

export const STRAIGHT_WINDOWS: readonly SeqWindow[] = Array.from({ length: 10 }, (_, start) => {
  const ranks = start === 0 ? [14, 2, 3, 4, 5] : [start + 1, start + 2, start + 3, start + 4, start + 5];
  return { ranks, top: ranks[ranks.length - 1] };
});

export const PAIR_WINDOWS: readonly SeqWindow[] = Array.from({ length: 12 }, (_, start) => {
  const ranks = start === 0 ? [14, 2, 3] : [start + 1, start + 2, start + 3];
  return { ranks, top: ranks[ranks.length - 1] };
});

export const PLATE_WINDOWS: readonly SeqWindow[] = Array.from({ length: 13 }, (_, start) => {
  const ranks = start === 0 ? [14, 2] : [start + 1, start + 2];
  return { ranks, top: ranks[ranks.length - 1] };
});

// ── 取某点数 need 张（可含逢人配补缺） ─────────────────
interface RankTake { use: number[]; wilds: number; }

function takeRank(
  s: HandState,
  rank: number,
  need: number,
  pivotIdx: number | null,
  roles: { rank: number; suit?: NonJokerSuit }[],
): RankTake | null {
  const use = emptyUse();
  let taken = 0;
  const idxs = [0, 1, 2, 3].map((si) => si * 13 + (rank - 2));
  if (pivotIdx !== null && idxs.includes(pivotIdx)) {
    use[pivotIdx] = 1;
    taken = 1;
  }
  for (const i of idxs) {
    while (taken < need && use[i] < s.counts[i]) {
      use[i] += 1;
      taken += 1;
    }
  }
  if (taken < need) {
    const missing = need - taken;
    for (let j = 0; j < missing; j++) roles.push({ rank });
    return { use, wilds: missing };
  }
  return { use, wilds: 0 };
}

// ── 顺子类花色分配枚举（不遗漏同花顺相关最优解） ───────
interface RankVariant { use: number[]; wilds: number; roles: { rank: number; suit?: NonJokerSuit }[]; }

function takeRankVariants(s: HandState, rank: number, need: number, pivotIdx: number | null): RankVariant[] {
  const idxs = [0, 1, 2, 3].map((si) => si * 13 + (rank - 2));
  const counts = idxs.map((i) => s.counts[i]);
  const total = counts.reduce((a, b) => a + b, 0);
  const pivotSuit = pivotIdx !== null && idxs.includes(pivotIdx) ? Math.floor(pivotIdx / 13) : -1;
  const out: RankVariant[] = [];
  const taken = [0, 0, 0, 0];

  const finish = (natural: number): void => {
    const wilds = need - natural;
    if (wilds < 0 || wilds > s.wilds) return;
    const use = emptyUse();
    for (let si = 0; si < 4; si++) if (taken[si] > 0) use[idxs[si]] = taken[si];
    const roles: { rank: number; suit?: NonJokerSuit }[] = [];
    for (let j = 0; j < wilds; j++) roles.push({ rank });
    out.push({ use, wilds, roles });
  };

  if (total < need) {
    for (let si = 0; si < 4; si++) taken[si] = counts[si];
    if (pivotSuit >= 0 && taken[pivotSuit] === 0) return out;
    finish(total);
    return out;
  }

  const rec = (si: number, remaining: number): void => {
    if (si === 4) { if (remaining === 0) finish(need); return; }
    const hi = Math.min(counts[si], remaining);
    for (let k = 0; k <= hi; k++) {
      taken[si] = k;
      rec(si + 1, remaining - k);
    }
    taken[si] = 0;
  };
  rec(0, need);

  return pivotSuit < 0 ? out : out.filter((v) => v.use[idxs[pivotSuit]] > 0);
}

interface SeqOption { use: number[]; wilds: number; roles: { rank: number; suit?: NonJokerSuit }[]; }

function seqOptions(
  s: HandState, ranks: readonly number[], perRank: number, pivotRank: number, pivotIdx: number,
): SeqOption[] {
  let acc: SeqOption[] = [{ use: emptyUse(), wilds: 0, roles: [] }];
  for (const r of ranks) {
    const opts = takeRankVariants(s, r, perRank, r === pivotRank ? pivotIdx : null);
    if (opts.length === 0) return [];
    const next: SeqOption[] = [];
    for (const a of acc) {
      for (const o of opts) {
        const w = a.wilds + o.wilds;
        if (w > s.wilds) continue;
        const use = a.use.slice();
        addInto(use, o.use);
        next.push({ use, wilds: w, roles: [...a.roles, ...o.roles] });
      }
    }
    acc = next;
    if (acc.length === 0) return [];
  }
  return acc;
}

// ── 组合候选生成（必须包含主元牌实例） ─────────────────
export function generateCandidates(s: HandState, pivotIdx: number, ctx: RuleContext, keepAllTypes = false): UsageCandidate[] {
  const out: UsageCandidate[] = [];
  const indexByKey = new Map<string, number>();
  const push = (c: UsageCandidate): void => {
    if (c.use[pivotIdx] === 0) return;
    if (c.wildUse > s.wilds) return;
    // 同一组牌 + 同一逢人配用量 + 同一主牌点 → 只保留最强牌型（如同花顺覆盖顺子）
    // keepAllTypes（identifyPlays 用）：同 (use, wildUse, keyRank) 下不同牌型都保留（如 连对9 与 钢板9）
    const k = keepAllTypes
      ? c.use.join(',') + '|' + c.wildUse + '|' + c.keyRank + '|' + c.type
      : c.use.join(',') + '|' + c.wildUse + '|' + c.keyRank;
    const existing = indexByKey.get(k);
    if (existing === undefined) {
      indexByKey.set(k, out.length);
      out.push(c);
    } else if (comboPower(c, ctx) > comboPower(out[existing], ctx)) {
      out[existing] = c;
    }
  };

  const pivotIsJoker = pivotIdx >= 52;
  const pivotRank = rankOfIdx(pivotIdx);

  // single
  {
    const use = emptyUse();
    use[pivotIdx] = 1;
    push({ type: 'single', use, wildUse: 0, size: 1, keyRank: pivotRank });
  }

  if (pivotIsJoker) {
    // 王的对子（两张同种王）
    if (s.counts[pivotIdx] >= 2) {
      const use = emptyUse();
      use[pivotIdx] = 2;
      push({ type: 'pair', use, wildUse: 0, size: 2, keyRank: pivotRank });
    }
    // 四大天王
    if (s.counts[JOKER_SMALL_IDX] >= 2 && s.counts[JOKER_BIG_IDX] >= 2) {
      const use = emptyUse();
      use[JOKER_SMALL_IDX] = 2;
      use[JOKER_BIG_IDX] = 2;
      push({ type: 'joker-bomb', use, wildUse: 0, size: 4, keyRank: pivotRank });
    }
    return out;
  }

  // ── 同点牌型：pair / triple ──
  for (const [type, need] of [['pair', 2], ['triple', 3]] as const) {
    const roles: { rank: number }[] = [];
    const r = takeRank(s, pivotRank, need, pivotIdx, roles);
    if (r) push({ type, use: r.use, wildUse: r.wilds, size: need, keyRank: pivotRank, wildRoles: roles });
  }

  // ── full-house：主元在三同张 ──
  {
    const rolesT: { rank: number }[] = [];
    const rt = takeRank(s, pivotRank, 3, pivotIdx, rolesT);
    if (rt) {
      for (let p = 2; p <= 14; p++) {
        if (p === pivotRank) continue;
        const rolesP: { rank: number }[] = [];
        const rp = takeRank(s, p, 2, null, rolesP);
        if (!rp) continue;
        const w = rt.wilds + rp.wilds;
        if (w > s.wilds) continue;
        const use = rt.use.slice();
        addInto(use, rp.use);
        push({ type: 'full-house', use, wildUse: w, size: 5, keyRank: pivotRank, wildRoles: [...rolesT, ...rolesP] });
      }
      // 王对作副牌（逢人配不能替王）
      for (const jIdx of [JOKER_SMALL_IDX, JOKER_BIG_IDX]) {
        if (s.counts[jIdx] >= 2) {
          const use = rt.use.slice();
          use[jIdx] = 2;
          push({ type: 'full-house', use, wildUse: rt.wilds, size: 5, keyRank: pivotRank, wildRoles: [...rolesT] });
        }
      }
    }
  }

  // ── full-house：主元在对子 ──
  {
    const rolesP: { rank: number }[] = [];
    const rp = takeRank(s, pivotRank, 2, pivotIdx, rolesP);
    if (rp) {
      for (let t = 2; t <= 14; t++) {
        if (t === pivotRank) continue;
        const rolesT: { rank: number }[] = [];
        const rt = takeRank(s, t, 3, null, rolesT);
        if (!rt) continue;
        const w = rp.wilds + rt.wilds;
        if (w > s.wilds) continue;
        const use = rp.use.slice();
        addInto(use, rt.use);
        push({ type: 'full-house', use, wildUse: w, size: 5, keyRank: t, wildRoles: [...rolesT, ...rolesP] });
      }
    }
  }

  // ── straight（花色分配全枚举，避免错过同花顺相关最优解） ──
  for (const w of STRAIGHT_WINDOWS) {
    if (!w.ranks.includes(pivotRank)) continue;
    for (const o of seqOptions(s, w.ranks, 1, pivotRank, pivotIdx)) {
      push({ type: 'straight', use: o.use, wildUse: o.wilds, size: 5, keyRank: w.top, wildRoles: o.roles });
    }
  }

  // ── consecutive-pairs ──
  for (const w of PAIR_WINDOWS) {
    if (!w.ranks.includes(pivotRank)) continue;
    for (const o of seqOptions(s, w.ranks, 2, pivotRank, pivotIdx)) {
      push({ type: 'consecutive-pairs', use: o.use, wildUse: o.wilds, size: 6, keyRank: w.top, wildRoles: o.roles });
    }
  }

  // ── steel-plate ──
  for (const w of PLATE_WINDOWS) {
    if (!w.ranks.includes(pivotRank)) continue;
    for (const o of seqOptions(s, w.ranks, 3, pivotRank, pivotIdx)) {
      push({ type: 'steel-plate', use: o.use, wildUse: o.wilds, size: 6, keyRank: w.top, wildRoles: o.roles });
    }
  }

  // ── straight-flush ──
  {
    const pivotSuitIdx = Math.floor(pivotIdx / 13);
    for (const w of STRAIGHT_WINDOWS) {
      if (!w.ranks.includes(pivotRank)) continue;
      let wilds = 0;
      const use = emptyUse();
      const roles: { rank: number; suit?: NonJokerSuit }[] = [];
      for (const r of w.ranks) {
        const idx = pivotSuitIdx * 13 + (r - 2);
        if (s.counts[idx] > 0) use[idx] += 1;
        else { wilds += 1; roles.push({ rank: r, suit: suitByIndex(pivotSuitIdx) }); }
      }
      if (wilds <= s.wilds) push({ type: 'straight-flush', use, wildUse: wilds, size: 5, keyRank: w.top, wildRoles: roles });
    }
  }

  // ── bomb（4 张及以上同点，可加逢人配） ──
  {
    const naturalIdxs = [0, 1, 2, 3].map((si) => si * 13 + (pivotRank - 2));
    const totalNatural = naturalIdxs.reduce((a, i) => a + s.counts[i], 0);
    const maxSize = totalNatural + s.wilds;
    for (let size = 4; size <= maxSize; size++) {
      const kMin = Math.max(1, size - s.wilds);
      const kMax = Math.min(totalNatural, size);
      for (let k = kMin; k <= kMax; k++) {
        const use = emptyUse();
        use[pivotIdx] = 1;
        let taken = 1;
        for (const i of naturalIdxs) {
          while (taken < k && use[i] < s.counts[i]) { use[i] += 1; taken += 1; }
        }
        if (taken < k) continue;
        const wildUse = size - k;
        push({
          type: 'bomb', use, wildUse, size, keyRank: pivotRank,
          wildRoles: Array.from({ length: wildUse }, () => ({ rank: pivotRank })),
        });
      }
    }
  }

  return out;
}

// ── 大小比较 ──────────────────────────────────────────
export function isBombType(t: ComboType): boolean {
  return t === 'bomb' || t === 'straight-flush' || t === 'joker-bomb';
}

export function bombPowerOf(c: ComboDesc): number {
  if (c.type === 'joker-bomb') return 9;
  if (c.type === 'straight-flush') return 3;
  if (c.type === 'bomb') {
    if (c.size === 4) return 1;
    if (c.size === 5) return 2;
    return 4 + (c.size - 6);
  }
  return 0;
}

export function comboPower(c: ComboDesc, ctx: RuleContext): number {
  if (isBombType(c.type)) return 1000 + bombPowerOf(c) * 100 + rankStrengthOf(c.type, c.keyRank, ctx.level);
  return TYPE_ORDER[c.type] * 100 + rankStrengthOf(c.type, c.keyRank, ctx.level);
}

function cmp(a: number, b: number): number { return a > b ? 1 : a < b ? -1 : 0; }

function compareBombs(a: ComboDesc, b: ComboDesc, ctx: RuleContext): number {
  if (a.type === 'joker-bomb' || b.type === 'joker-bomb') {
    if (a.type === b.type) return 0;
    return a.type === 'joker-bomb' ? 1 : -1;
  }
  if (a.type === 'straight-flush' && b.type === 'straight-flush') {
    return cmp(rankStrengthOf(a.type, a.keyRank, ctx.level), rankStrengthOf(b.type, b.keyRank, ctx.level));
  }
  if (a.type === 'bomb' && b.type === 'bomb') {
    if (a.size !== b.size) return cmp(a.size, b.size);
    return cmp(priorityOf(a.keyRank, ctx.level), priorityOf(b.keyRank, ctx.level));
  }
  if (a.type === 'straight-flush' && b.type === 'bomb') return b.size <= 5 ? 1 : -1;
  if (a.type === 'bomb' && b.type === 'straight-flush') return a.size >= 6 ? 1 : -1;
  return 0;
}

export function beats(attacker: ComboDesc, defender: ComboDesc, ctx: RuleContext): boolean {
  const aB = isBombType(attacker.type);
  const dB = isBombType(defender.type);
  if (aB || dB) {
    if (!aB) return false;
    if (!dB) return true;
    return compareBombs(attacker, defender, ctx) > 0;
  }
  if (attacker.type !== defender.type) return false;
  if (attacker.size !== defender.size) return false;
  return rankStrengthOf(attacker.type, attacker.keyRank, ctx.level) > rankStrengthOf(defender.type, defender.keyRank, ctx.level);
}

// ── 牌型识别 ──────────────────────────────────────────
export interface ComboInterpretation {
  readonly type: ComboType;
  readonly power: number;
  readonly keyRank: number;
}

export function recognize(cards: readonly Card[], ctx: RuleContext): ComboInterpretation[] {
  if (cards.length === 0) return [];
  const st = stateFromCards(cards, ctx);
  if (sumCounts(st) === 0) {
    if (st.wilds === 1) return [{ type: 'single', power: comboPower({ type: 'single', size: 1, keyRank: ctx.level }, ctx), keyRank: ctx.level }];
    if (st.wilds === 2) return [{ type: 'pair', power: comboPower({ type: 'pair', size: 2, keyRank: ctx.level }, ctx), keyRank: ctx.level }];
    return [];
  }
  const pivotIdx = firstNonZeroIdx(st);
  const cands = generateCandidates(st, pivotIdx, ctx);
  const out: ComboInterpretation[] = [];
  const seen = new Set<ComboType>();
  for (const c of cands) {
    if (c.wildUse !== st.wilds) continue;
    let eq = true;
    for (let i = 0; i < TYPE_COUNT; i++) if (c.use[i] !== st.counts[i]) { eq = false; break; }
    if (!eq || seen.has(c.type)) continue;
    seen.add(c.type);
    out.push({ type: c.type, power: comboPower(c, ctx), keyRank: c.keyRank });
  }
  return out;
}

// ── 分组校验 ──────────────────────────────────────────
export interface ValidationError {
  readonly code: 'uncovered-card' | 'duplicate-card' | 'unknown-card' | 'invalid-combo';
  readonly cardIds?: readonly string[];
  readonly comboIndex?: number;
  readonly message: string;
}

export function validateDecomposition(
  hand: readonly Card[],
  groups: readonly (readonly Card[])[],
  ctx: RuleContext,
): ValidationError[] {
  const errs: ValidationError[] = [];
  const handIds = new Set(hand.map((c) => c.id));
  const seen = new Set<string>();
  groups.forEach((g, gi) => {
    for (const c of g) {
      if (!handIds.has(c.id)) errs.push({ code: 'unknown-card', message: `unknown card ${c.id}`, cardIds: [c.id], comboIndex: gi });
      else if (seen.has(c.id)) errs.push({ code: 'duplicate-card', message: `duplicate card ${c.id}`, cardIds: [c.id], comboIndex: gi });
      else seen.add(c.id);
    }
    if (g.length > 0 && recognize(g, ctx).length === 0) {
      errs.push({ code: 'invalid-combo', message: `group ${gi} is not a valid combo`, comboIndex: gi, cardIds: g.map((c) => c.id) });
    }
  });
  for (const c of hand) if (!seen.has(c.id)) errs.push({ code: 'uncovered-card', message: `uncovered card ${c.id}`, cardIds: [c.id] });
  return errs;
}
