import type { Card, RuleContext } from '../../guandan-core/src/types';
import { groupBreakdowns, type GroupBreakdown } from '../../guandan-core/src/evaluate';
import { COMBO_LABEL } from './labels';

interface ValueBreakdownProps {
  groups: readonly (readonly Card[])[];
  ctx: RuleContext;
  returnValue: number;
}

const SEGMENTS: ReadonlyArray<{ key: keyof GroupBreakdown; label: string; cls: string }> = [
  { key: 'groupBase', label: '组合基础', cls: 'vb-base' },
  { key: 'rank', label: '牌点', cls: 'vb-rank' },
  { key: 'bomb', label: '炸弹', cls: 'vb-bomb' },
  { key: 'control', label: '控制', cls: 'vb-control' },
];

/** 价值分解面板：逐组显示 groupBase / rank / bomb / control / residue 的贡献条（v3） */
export default function ValueBreakdown({ groups, ctx, returnValue }: ValueBreakdownProps) {
  const bds = groupBreakdowns(groups, ctx);
  if (bds.length === 0) return null;
  const maxExtent = Math.max(
    1,
    ...bds.map((b) => b.groupBase + b.rank + b.bomb + b.control + Math.abs(b.residue)),
  );
  const total = bds.reduce((s, b) => s + b.total, 0);

  return (
    <div className="vb-panel">
      <div className="vb-head">
        <span className="eyebrow">价值分解 · 逐组</span>
        <span className="compare-meta">组价值合计 {total} · 回手 {returnValue}（另计）</span>
      </div>
      <div className="vb-legend">
        {SEGMENTS.map((s) => (
          <span key={s.key}><i className={`vb-swatch ${s.cls}`} />{s.label}</span>
        ))}
        <span><i className="vb-swatch vb-residue" />单张碎片</span>
      </div>
      <div className="vb-list">
        {bds.map((b, i) => (
          <div className="vb-row" key={i}>
            <span className="vb-label">{COMBO_LABEL[b.type]}</span>
            <div className="vb-track">
              {SEGMENTS.map((s) => {
                const v = Number(b[s.key]);
                return v > 0 ? (
                  <i
                    key={s.key}
                    className={`vb-seg ${s.cls}`}
                    style={{ width: `${(v / maxExtent) * 100}%` }}
                    title={`${s.label} +${v}`}
                  />
                ) : null;
              })}
              {b.residue < 0 && (
                <i
                  className="vb-seg vb-residue"
                  style={{ width: `${(-b.residue / maxExtent) * 100}%` }}
                  title={`单张碎片 ${b.residue}`}
                />
              )}
            </div>
            <span className="vb-total">{b.total > 0 ? `+${b.total}` : b.total}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
