#!/usr/bin/env python3
"""KSCB 解码与校验（供人工验证）

卡牌编码（源自 DanKS services/v2/arranger/common/hand.go；已用数据验证）:
    tile = suit << 4 | value
    suit : 1=♠ 2=♥ 3=♣ 4=♦ 5=王
    value: 1=A, 2..10, 11=J, 12=Q, 13=K, 14=小王(=94), 15=大王(=95)

pattern 码（源自 DanKS services/v2/arranger/common/pattern.go）:
    1 单张 / 2 对子 / 3 三连对 / 4 三同张 / 5 钢板 / 6 顺子 / 7 三带对 / 8 炸弹(普通/同花顺/四王)

校验项:
    [1] 发牌事件编码出现 54 种、各 2610 次（=1305 场 × 2 副）
    [2] 每个 pattern 的牌按我们的规则（含 红桃级牌=逢人配）判定是否合法
    [3] 逐事件回放（发牌 → 出牌扣牌 → 过），确认 出牌 ⊆ 手牌
    [4] level 来源：event_id 1 的 data.guestteam.level / hostteam.level（911 场）
        或 tiles=[a,b]（394 场，rounds[0] 均为 [2,2] → 级牌 2）
    [5] 打样：GD_MATCH_0001 rounds[0] 解码后的发牌与出牌

用法: python3 scripts/kscb_verify.py [path-to-guandan_matches.jsonl.gz]
默认读取 ../../../../raw/datasets/guandan_matches.jsonl.gz
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from collections import Counter

SUIT_SYM = "♠♥♣♦"
PATTERN_NAME = {
    1: "单张", 2: "对子", 3: "三连对", 4: "三同张",
    5: "钢板", 6: "顺子", 7: "三带对", 8: "炸弹",
}
SEQ = [14, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]  # A..A：A 可当 1
STRAIGHT = [tuple(SEQ[i:i + 5]) for i in range(len(SEQ) - 4)]
PAIR3 = [tuple(SEQ[i:i + 3]) for i in range(len(SEQ) - 2)]
PLATE = [tuple(SEQ[i:i + 2]) for i in range(len(SEQ) - 1)]


def card_str(c: int) -> str:
    if c == 94:
        return "小王"
    if c == 95:
        return "大王"
    s, v = c >> 4, c & 0xF
    r = {1: "A", 11: "J", 12: "Q", 13: "K"}.get(v, str(v))
    return SUIT_SYM[s - 1] + r


def rank_of(c: int) -> int:
    """KSCB code → 本 vault 核心的 rank（2..14=A，15 小王，16 大王）"""
    if c == 94:
        return 15
    if c == 95:
        return 16
    v = c & 0xF
    return 14 if v == 1 else v


def heart_wild_code(level: int) -> int:
    """级牌 level（2..14, 14=A）→ 红桃级牌 tile code"""
    v = 1 if level == 14 else level
    return (2 << 4) | v


def _ok_straight(ranks, w):
    return any(all(r in wd for r in ranks) and sum((Counter(wd) - Counter(ranks)).values()) <= w
               for wd in STRAIGHT)


def _ok_seq(ranks, w, windows, mult):
    c = Counter(ranks)
    return any(all(r in wd for r in ranks) and sum(max(0, mult - c.get(r, 0)) for r in wd) <= w
               for wd in windows)


def _ok_multi(ranks, w, n):
    c = Counter(ranks)
    return (len(c) == 0 and w >= n) or (len(c) == 1 and next(iter(c.values())) + w >= n)


def _ok_full(ranks, w):
    c = Counter(ranks)
    for a in set(list(c) + [2]):
        for b in set(list(c) + [2]):
            if a == b:
                continue
            rest = sum(v for r, v in c.items() if r not in (a, b))
            if rest == 0 and max(0, 3 - c[a]) + max(0, 2 - c[b]) <= w:
                return True
    return False


def valid_play(pattern: int, codes, wild_code: int) -> bool:
    w = codes.count(wild_code)
    rest = [c for c in codes if c != wild_code]
    ranks = [rank_of(c) for c in rest]
    n = len(codes)
    if pattern == 1:
        return n == 1
    if pattern == 2:
        return _ok_multi(ranks, w, 2)
    if pattern == 4:
        return _ok_multi(ranks, w, 3)
    if pattern == 3:
        return _ok_seq(ranks, w, PAIR3, 2)
    if pattern == 5:
        return _ok_seq(ranks, w, PLATE, 3)
    if pattern == 6:
        return n == 5 and _ok_straight(ranks, w)
    if pattern == 7:
        return _ok_full(ranks, w)
    if pattern == 8:
        if all(c >= 90 for c in codes):
            return n == 4 and codes.count(94) == 2 and codes.count(95) == 2
        if any(c >= 90 for c in codes):
            return False
        c = Counter(ranks)
        if len(c) == 1 and len(ranks) + w >= n:
            return True
        if n == 5 and _ok_straight(ranks, w) and len({c >> 4 for c in codes if c != wild_code}) == 1:
            return True
        return False
    return False


def level_of_round(events):
    """从 event_id 1 读该圈级牌：(level, 来源说明) 或 (None, 原因)"""
    ev1 = [e for e in events if e.get("event_id") == 1]
    if not ev1:
        return None, "no-event1"
    e = ev1[0]
    if isinstance(e.get("data"), dict) and "guestteam" in e["data"]:
        gl = e["data"]["guestteam"]["level"]
        hl = e["data"]["hostteam"]["level"]
        return gl, f"data(guest={gl},host={hl})"
    ts = e.get("tiles") or []
    if len(ts) >= 2:
        vals = [((t & 0xF) or 0) for t in ts]
        lv = 14 if vals[0] == 1 else vals[0]
        return lv, f"tiles({ts})"
    return None, "unknown"


def main() -> int:
    default = os.path.join(os.path.dirname(__file__), "../../../../raw/datasets/guandan_matches.jsonl.gz")
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.normpath(default)
    print(f"dataset: {path}")
    deal_codes = Counter()
    pattern_totals = Counter()
    pattern_ok = Counter()
    replay_plays = 0
    replay_pass = 0
    replay_faults = 0
    level_dist = Counter()
    level_src = Counter()
    level_mismatch = 0
    per_match_level = {}
    first_match_events = None

    with gzip.open(path, "rt") as f:
        for line in f:
            m = json.loads(line)
            r = m["rounds"][0]
            for e in r["events"]:
                if e.get("event_id") == 2 and "tiles" in e:
                    deal_codes.update(e["tiles"])

            lv, src = level_of_round(r["events"])
            level_src[src.split("(")[0]] += 1
            if src.startswith("data"):
                gl, hl = [int(x.split("=")[1]) for x in src.split("(")[1].rstrip(")").split(",")]
                if gl != hl:
                    level_mismatch += 1
            if lv is not None:
                level_dist[lv] += 1
            per_match_level[m["sample_id"]] = lv

            W = heart_wild_code(lv) if lv else None
            hand = {}
            for e in r["events"]:
                eid = e.get("event_id")
                if eid == 2 and "tiles" in e:
                    hand[e["uid"]] = Counter(e["tiles"])
                elif eid == 3 and "tiles" in e:
                    replay_plays += 1
                    ts = Counter(e["tiles"])
                    u = e["uid"]
                    if not hand.get(u) or any(hand[u][c] < ts[c] for c in ts):
                        replay_faults += 1
                    else:
                        hand[u] -= ts
                    if "pattern" in e:
                        p = e["pattern"]
                        pattern_totals[p] += 1
                        if W is not None and valid_play(p, e["tiles"], W):
                            pattern_ok[p] += 1
                elif eid == 4:
                    replay_pass += 1

            if m["sample_id"] == "GD_MATCH_0001":
                first_match_events = (r, lv)

    print("\n[1] 发牌编码（rounds[0] × 1305）")
    print(f"    distinct={len(deal_codes)}  counts={sorted(set(deal_codes.values()))}  (期望 54 种、各 2610 = 1305×2)")
    print("    例：17=" + card_str(17) + " 18=" + card_str(18) + " 34=" + card_str(34)
          + " 94=" + card_str(94) + " 95=" + card_str(95))

    print("\n[2] pattern 合法性（用各场 level / 红桃级牌逢人配）")
    for p in sorted(pattern_totals):
        print(f"    {p} {PATTERN_NAME.get(p, '?'):4s}: {pattern_ok[p]}/{pattern_totals[p]} 合法")

    print("\n[3] 回放校验（rounds[0]）")
    print(f"    plays={replay_plays}  passes={replay_pass}  replay_faults={replay_faults}")

    print("\n[4] level 来源与分布（rounds[0]）")
    print(f"    sources: {dict(level_src)}  (guest!=host: {level_mismatch})")
    print(f"    level distribution: {dict(sorted(level_dist.items()))}")
    abnormal = [(sid, lv) for sid, lv in per_match_level.items() if lv != 2]
    print(f"    非 level=2 的记录: {abnormal}")

    if first_match_events is not None:
        r, lv = first_match_events
        print("\n[5] 打样：GD_MATCH_0001 rounds[0]  level=", lv)
        for e in r["events"]:
            if e.get("event_id") == 2 and "tiles" in e:
                print(f"    {e['uid']} 起手: " + " ".join(card_str(c) for c in e["tiles"]))
        shown = 0
        for e in r["events"]:
            if e.get("event_id") == 3 and "pattern" in e and shown < 12:
                print(f"    {e['uid']} 出 {PATTERN_NAME[e['pattern']]}: "
                      + " ".join(card_str(c) for c in e["tiles"]))
                shown += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
