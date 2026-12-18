export interface ChartPoint { id: string; gap: number; valueGap: number }

export function GapChart({ points }: { points: ChartPoint[] }) {
  if (points.length === 0) return <p className="spark-empty">暂无记录</p>;
  const W = 300;
  const H = 142;
  const padL = 16;
  const padR = 30;
  const padTop = 12;
  const padBottom = 20;
  const plotW = W - padL - padR;
  const plotH = H - padTop - padBottom;
  const maxGap = Math.max(1, ...points.map((p) => p.gap));
  const maxVal = Math.max(1, ...points.map((p) => Math.abs(p.valueGap)));
  const step = points.length > 1 ? plotW / (points.length - 1) : 0;
  const x = (i: number): number => (points.length === 1 ? padL + plotW / 2 : padL + i * step);
  const yGap = (v: number): number => padTop + plotH * (1 - v / maxGap);
  const midY = padTop + plotH / 2;
  const yVal = (v: number): number => midY - (v / maxVal) * (plotH / 2);
  const gapLine = points.map((p, i) => `${x(i)},${yGap(p.gap)}`).join(' ');
  const valLine = points.map((p, i) => `${x(i)},${yVal(p.valueGap)}`).join(' ');

  const gapTicks = [...new Set([0, Math.round(maxGap / 2), maxGap])].filter((v) => v >= 0 && v <= maxGap);
  const valTicks = [-maxVal, 0, maxVal];
  const xTickIdx = [...new Set([0, points.length - 1])];

  return (
    <svg className="chart-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="最近若干局的手数差与价值差曲线">
      {/* 左轴：手数差（金）  右轴：价值差（青，含负值）  底轴：第 N 次有效提交 */}
      <line x1={padL} x2={padL} y1={padTop} y2={padTop + plotH} className="chart-axis" />
      <line x1={padL + plotW} x2={padL + plotW} y1={padTop} y2={padTop + plotH} className="chart-axis" />
      <line x1={padL} x2={padL + plotW} y1={padTop + plotH} y2={padTop + plotH} className="chart-axis" />
      {gapTicks.map((v) => (
        <g key={`g${v}`}>
          <line x1={padL - 3} x2={padL} y1={yGap(v)} y2={yGap(v)} className="chart-axis" />
          <text x={padL - 5} y={yGap(v) + 3} textAnchor="end" className="chart-tick chart-tick-gap">{v}</text>
        </g>
      ))}
      {valTicks.map((v) => (
        <g key={`v${v}`}>
          <line x1={padL + plotW} x2={padL + plotW + 3} y1={yVal(v)} y2={yVal(v)} className="chart-axis" />
          <text x={padL + plotW + 5} y={yVal(v) + 3} textAnchor="start" className="chart-tick chart-tick-val">{v > 0 ? `+${v}` : v}</text>
        </g>
      ))}
      {xTickIdx.map((i) => (
        <text key={`x${i}`} x={x(i)} y={H - 5} textAnchor="middle" className="chart-tick">{i + 1}</text>
      ))}
      <line x1={padL} x2={padL + plotW} y1={midY} y2={midY} className="chart-zero" />
      <polyline points={gapLine} className="chart-line-gap" />
      <polyline points={valLine} className="chart-line-val" />
      {points.map((p, i) => (
        <g key={p.id}>
          <circle cx={x(i)} cy={yGap(p.gap)} r="2.6" className="chart-dot-gap"><title>{`手数差 ${p.gap}`}</title></circle>
          <circle cx={x(i)} cy={yVal(p.valueGap)} r="2.6" className="chart-dot-val"><title>{`价值差 ${p.valueGap}`}</title></circle>
        </g>
      ))}
    </svg>
  );
}
