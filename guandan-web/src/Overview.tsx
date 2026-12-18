import type { AttemptRecord } from './storage';
import { buildOverview } from './stats';
import { GapChart } from './GapChart';
import { COMBO_LABEL } from './labels';

interface OverviewProps {
  attempts: AttemptRecord[];
  onBack: () => void;
  onClear: () => void;
}

export default function Overview({ attempts, onBack, onClear }: OverviewProps) {
  const o = buildOverview(attempts);
  const validPoints = attempts.filter((a) => a.valid).slice(-12).map((a) => ({
    id: a.id,
    gap: a.gap,
    valueGap: a.valueGap ?? 0,
  }));
  const empty = o.total === 0;

  return (
    <main className="overview-shell">
      <div className="overview-head">
        <div>
          <div className="eyebrow">OVERVIEW · MY DECOMPOSITION LEVEL</div>
          <h2>我的拆牌水平</h2>
        </div>
        <div className="overview-actions">
          <button type="button" className="btn btn-ghost" onClick={onBack}>← 返回训练台</button>
          {!empty && <button type="button" className="link-btn" onClick={onClear}>清空记录</button>}
        </div>
      </div>

      <section className="panel overview-hero">
        <div className="hero-left">
          <div className="eyebrow">综合评级</div>
          <div className="hero-level">{o.levelName}</div>
          <div className="hero-score">综合指数 <b>{o.levelScore}</b><span> / 100</span></div>
          <p className="hero-blurb">{o.levelBlurb}</p>
        </div>
        <div className="hero-right">
          <div className="hero-meta">累计提交 <b>{o.total}</b> 次 · 有效 <b>{o.valid}</b> 次</div>
          <div className="hero-meta">最高连续最优 <b>{o.bestStreak}</b> 题 · 当前连续 <b>{o.streak}</b> 题</div>
        </div>
      </section>

      {empty ? (
        <section className="panel">
          <p className="empty-note">还没有训练记录。回到训练台完成几道拆牌题后，这里会展示你的水平总览。</p>
          <button type="button" className="btn btn-primary" onClick={onBack}>去训练</button>
        </section>
      ) : (
        <>
          <section className="panel">
            <div className="panel-head">
              <span className="eyebrow">关键指标</span>
              <span className="eyebrow">METRICS</span>
            </div>
            <div className="overview-metrics">
              <div className="stat"><span className="stat-label">累计提交</span><span className="stat-value">{o.total}</span></div>
              <div className="stat"><span className="stat-label">最优率</span><span className="stat-value">{o.optimalRate}%</span></div>
              <div className="stat"><span className="stat-label">平均手数差</span><span className="stat-value">{o.avgGap.toFixed(1)}</span></div>
              <div className="stat"><span className="stat-label">平均价值差</span><span className="stat-value">{o.avgValueGap.toFixed(1)}</span></div>
              <div className="stat"><span className="stat-label">平均用时</span><span className="stat-value">{(o.avgTimeMs / 1000).toFixed(1)}s</span></div>
              <div className="stat"><span className="stat-label">最高连最优</span><span className="stat-value">{o.bestStreak}</span></div>
            </div>
          </section>

          <div className="overview-grid">
            <section className="panel">
              <div className="panel-head"><span className="eyebrow">能力维度</span></div>
              <div className="dim-list">
                {o.dims.map((d) => (
                  <div className="dim-row" key={d.label}>
                    <span className="dim-label">{d.label}</span>
                    <span className="dim-bar"><i style={{ width: `${d.value}%` }} /></span>
                    <span className="dim-num">{d.value}</span>
                  </div>
                ))}
              </div>
            </section>

            <section className="panel">
              <div className="panel-head"><span className="eyebrow">逐手评价 · 历史最优命中</span></div>
              {o.comboStats.length === 0 ? (
                <p className="empty-note">完成一次合法提交后出现。</p>
              ) : (
                <div className="dim-list">
                  {o.comboStats.slice(0, 10).map((e) => (
                    <div className="dim-row" key={e.type}>
                      <span className="dim-label">{COMBO_LABEL[e.type as keyof typeof COMBO_LABEL] ?? e.type}</span>
                      <span className="dim-bar"><i style={{ width: `${e.rate}%` }} /></span>
                      <span className="dim-num">{e.rate}% · {e.ok}/{e.total}</span>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>

          <section className="panel">
            <div className="panel-head">
              <span className="eyebrow">差距曲线 · 最近 12 局</span>
              <span className="eyebrow">手数差 / 价值差</span>
            </div>
            <GapChart points={validPoints} />
            <div className="chart-legend">
              <span><i className="legend-dot gap" />手数差</span>
              <span><i className="legend-dot val" />价值差</span>
            </div>
          </section>

          <section className="panel">
            <div className="panel-head"><span className="eyebrow">最近记录</span><span className="eyebrow">最近 {o.recent.length} 条</span></div>
            <div className="overview-table-wrap">
              <table className="overview-table">
                <thead>
                  <tr>
                    <th>时间</th>
                    <th>结果</th>
                    <th>手数</th>
                    <th>手数差</th>
                    <th>价值差</th>
                    <th>用时</th>
                  </tr>
                </thead>
                <tbody>
                  {o.recent.map((a) => (
                    <tr key={a.id}>
                      <td>{new Date(a.timestamp).toLocaleString('zh-CN', { month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit' })}</td>
                      <td className={a.isOptimal ? 'ok' : a.gap > 0 ? 'bad' : ''}>{a.isOptimal ? '最优' : a.gap > 0 ? `差 ${a.gap} 手` : '价值低'}</td>
                      <td>{a.hands} / {a.optimalHands}</td>
                      <td>{a.gap}</td>
                      <td>{a.valueGap ?? 0}</td>
                      <td>{(a.elapsedMs / 1000).toFixed(1)}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </main>
  );
}
