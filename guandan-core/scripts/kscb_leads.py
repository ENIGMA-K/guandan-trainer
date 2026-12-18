#!/usr/bin/env python3
"""从 KSCB 提取 v4 校准样本：rounds[0] 的 lead（自由出牌）决策，手牌 ≤ 13 张。

用法: python3 scripts/kscb_leads.py [path-to-guandan_matches.jsonl.gz]
输出: work/notes/kscb-leads-round0.jsonl
  每行: {"sid","level","hand","action","pattern","hand_size"}
  hand   = 出牌前该玩家手牌（tile 码，见 kscb_verify.py 的编码说明）
  action = 该玩家实际出的牌（lead = 上一墩所有人都过，或本局第一手）

lead 判定：事件流里，event 3（出牌）前连续 event 4（过）≥3 次，或本局第一次出牌。
level 取自 event_id 1（data.guestteam.level 或 tiles 的 [a,b]）。
"""
from __future__ import annotations

import gzip
import json
import os
import sys


def level_of(events):
    e1 = [e for e in events if e.get("event_id") == 1][0]
    if isinstance(e1.get("data"), dict) and "guestteam" in e1["data"]:
        return e1["data"]["guestteam"]["level"]
    ts = e1.get("tiles", [])
    v = ts[0] & 0xF
    return 14 if v == 1 else v


def main() -> int:
    default_in = os.path.join(os.path.dirname(__file__), "../../../../raw/datasets/guandan_matches.jsonl.gz")
    default_out = os.path.join(os.path.dirname(__file__), "../../../../work/notes/kscb-leads-round0.jsonl")
    in_path = os.path.normpath(sys.argv[1] if len(sys.argv) > 1 else default_in)
    out_path = os.path.normpath(sys.argv[2] if len(sys.argv) > 2 else default_out)

    rows = []
    with gzip.open(in_path, "rt") as f:
        for line in f:
            m = json.loads(line)
            r = m["rounds"][0]
            lv = level_of(r["events"])
            hand = {}
            passes = 0
            first = True
            for e in r["events"]:
                eid = e.get("event_id")
                if eid == 2 and "tiles" in e:
                    hand[e["uid"]] = list(e["tiles"])
                elif eid == 3 and "tiles" in e:
                    u = e["uid"]
                    is_lead = first or passes >= 3
                    if is_lead and u in hand and len(hand[u]) <= 13:
                        rows.append({
                            "sid": m["sample_id"], "level": lv,
                            "hand": list(hand[u]), "action": list(e["tiles"]),
                            "pattern": e.get("pattern"), "hand_size": len(hand[u]),
                        })
                    hc = {}
                    for t in hand.get(u, []):
                        hc[t] = hc.get(t, 0) + 1
                    for t in e["tiles"]:
                        hc[t] = hc.get(t, 0) - 1
                    hand[u] = [t for t, c in hc.items() if c > 0 for _ in range(c)]
                    passes = 0
                    first = False
                elif eid == 4:
                    passes += 1

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as g:
        for x in rows:
            g.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"leads written: {len(rows)} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
