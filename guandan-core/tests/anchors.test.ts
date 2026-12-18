import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { parseHand } from '../src/cards';
import { solve } from '../src/solver';
import type { RuleContext } from '../src/types';

interface Anchor {
  id: string;
  level: number;
  hand: string;
  expectedMinHands: number;
  tags: string[];
}

const raw = JSON.parse(
  readFileSync(new URL('../data/anchors.json', import.meta.url), 'utf8'),
) as { anchors: Anchor[] };

describe('anchors v0（合成锚点牌例）', () => {
  for (const a of raw.anchors) {
    it(`${a.id} → minHands ${a.expectedMinHands}`, () => {
      const ctx: RuleContext = { level: a.level, variantId: 'official' };
      const res = solve(parseHand(a.hand), ctx, { k: 2, timeoutMs: 4000 });
      expect(res.minHands).toBe(a.expectedMinHands);
    });
  }
});
