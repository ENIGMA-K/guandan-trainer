// 总览视图：完整对局战绩 / 级数曲线 / 最近记录

import { useMemo, useState } from 'react';
import { buildGameStats } from './stats';
import type { Store } from './storage';
import { SIDE_PAD_OPTIONS, TEAM_LABEL, levelLabel } from './labels';
import { buildGameMessages, buildMultiGameMessages } from './aiCoach';
import { useAiCoach, AiKeyPanel, AiResultPanel } from './AiCoachUi';

interface OverviewProps {
  readonly store: Store;
  readonly sidePad: number;
  readonly onSidePad: (v: number) => void;
  readonly onBack: () => void;
  readonly onClear: () => void;
}

function fmtTime(ms: number): string {
  return new Date(ms).toLocaleString('zh-CN', {
    month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit',
  });
}

function LevelChart({ points }: { points: Array<{ mine: number; theirs: number }> }) {
  if (points.length === 0) {
    return <p className="spark-empty">暂无完整一局记录（完整一局里每副都会记录级数走势）。</p>;
  }
  const W = 300;
  const H = 142;
  const padL = 16;
  const padR = 30;
  const padT = 12;
  const padB = 20;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const step = points.length > 1 ? plotW / (points.length - 1) : 0;
  const x = (i: number): number => (points.length === 1 ? padL + plotW / 2 : padL + i * step);
  const y = (v: number): number => padT + plotH * (1 - (v - 2) / 12);
  const mineLine = points.map((p, i) => `${x(i)},${y(p.mine)}`).join(' ');
  const theirsLine = points.map((p, i) => `${x(i)},${y(p.theirs)}`).join(' ');
  const ticks = [2, 8, 14];
  const xTickIdx = [...new Set([0, points.length - 1])];

  return (
    <svg className="chart-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="级数曲线：我方与对方级数走势">
      <line x1={padL} x2={padL} y1={padT} y2={padT + plotH} className="chart-axis" />
      <line x1={padL} x2={padL + plotW} y1={padT + plotH} y2={padT + plotH} className="chart-axis" />
      {ticks.map((v) => (
        <g key={v}>
          <line x1={padL - 3} x2={padL} y1={y(v)} y2={y(v)} className="chart-axis" />
          <text x={padL - 5} y={y(v) + 3} textAnchor="end" className="chart-tick chart-tick-gap">{levelLabel(v)}</text>
        </g>
      ))}
      {xTickIdx.map((i) => (
        <text key={`x${i}`} x={x(i)} y={H - 5} textAnchor="middle" className="chart-tick">{i + 1}</text>
      ))}
      <polyline points={mineLine} className="chart-line-gap" />
      <polyline points={theirsLine} className="chart-line-val" />
      {points.map((p, i) => (
        <g key={i}>
          <circle cx={x(i)} cy={y(p.mine)} r="1.7" className="chart-dot-gap">
            <title>{`我方级数 ${levelLabel(p.mine)}`}</title>
          </circle>
          <circle cx={x(i)} cy={y(p.theirs)} r="1.7" className="chart-dot-val">
            <title>{`对方级数 ${levelLabel(p.theirs)}`}</title>
          </circle>
        </g>
      ))}
    </svg>
  );
}

export default function Overview({ store, sidePad, onSidePad, onBack, onClear }: OverviewProps) {
  const s = useMemo(() => buildGameStats(store), [store]);
  const empty = s.totalDeals === 0 && s.fullGames === 0;

  // AI 教练：某一局 / 若干局 分析
  const ai = useAiCoach();
  const gamesNewest = useMemo(() => store.games.slice().reverse(), [store.games]);
  const [gamePick, setGamePick] = useState(0);

  function analyzeGame(): void {
    const g = gamesNewest[Math.min(gamePick, Math.max(0, gamesNewest.length - 1))];
    if (!g) return;
    ai.run(`某一局 · ${fmtTime(g.startedAt)} · ${g.records.length} 副`, buildGameMessages(g));
  }

  function analyzeMulti(): void {
    ai.run(`若干局 · 最近 ${store.history.length} 副记录`, buildMultiGameMessages(store));
  }

  return (
    <main className="overview-shell">
      <div className="overview-head">
        <div>
          <div className="eyebrow">OVERVIEW · MY FULL-GAME LEVEL</div>
          <h2>全局训练总览</h2>
        </div>
        <div className="overview-actions">
          <button type="button" className="btn btn-ghost" onClick={onBack}>← 返回牌桌</button>
          {!empty && <button type="button" className="link-btn" onClick={onClear}>清空记录</button>}
        </div>
      </div>

      {empty ? (
        <section className="panel">
          <p className="empty-note">还没有记录。回到牌桌打完一副牌后，这里会展示你的全局训练总览。</p>
          <button type="button" className="btn btn-primary" onClick={onBack}>去牌桌</button>
        </section>
      ) : (
        <>
          <section className="panel">
            <div className="panel-head">
              <span className="eyebrow">关键指标</span>
              <span className="eyebrow">METRICS</span>
            </div>
            <div className="overview-metrics">
              <div className="stat"><span className="stat-label">完整对局</span><span className="stat-value">{s.fullGames}</span></div>
              <div className="stat"><span className="stat-label">胜 / 负</span><span className="stat-value">{s.fullWins} / {s.fullLosses}</span></div>
              <div className="stat"><span className="stat-label">胜率</span><span className="stat-value">{s.fullGames ? `${Math.round((s.fullWins / s.fullGames) * 100)}%` : '—'}</span></div>
              <div className="stat"><span className="stat-label">总副数</span><span className="stat-value">{s.totalDeals}</span></div>
              <div className="stat"><span className="stat-label">决策一致率</span><span className="stat-value">{s.decisions ? `${s.matchRate}%` : '—'}</span></div>
              <div className="stat"><span className="stat-label">决策数</span><span className="stat-value">{s.decisions}</span></div>
            </div>
          </section>

          <section className="panel">
            <div className="panel-head">
              <span className="eyebrow">级数曲线 · 最近 {s.levelCurve.length} 副（完整一局）</span>
              <span className="eyebrow">我方 / 对方</span>
            </div>
            <LevelChart points={s.levelCurve} />
            <div className="chart-legend">
              <span><i className="legend-dot gap" />我方级数</span>
              <span><i className="legend-dot val" />对方级数</span>
            </div>
          </section>

          <section className="panel">
            <div className="panel-head">
              <span className="eyebrow">最近记录</span>
              <span className="eyebrow">最近 {s.recentDeals.length} 条</span>
            </div>
            <div className="overview-table-wrap">
              <table className="overview-table">
                <thead>
                  <tr>
                    <th>时间</th>
                    <th>模式</th>
                    <th>副</th>
                    <th>级牌</th>
                    <th>头游方</th>
                    <th>升级</th>
                    <th>决策一致</th>
                  </tr>
                </thead>
                <tbody>
                  {s.recentDeals.map((d, i) => (
                    <tr key={`${d.at}-${i}`}>
                      <td>{fmtTime(d.at)}</td>
                      <td>{d.mode === 'full' ? '完整' : '单副'}</td>
                      <td>{d.dealNo}</td>
                      <td>{levelLabel(d.level)}</td>
                      <td className={d.winnerTeam === 0 ? 'ok' : 'bad'}>{TEAM_LABEL[d.winnerTeam]}</td>
                      <td>+{d.delta}{d.overA ? ' · 过 A' : ''}</td>
                      <td>{d.decisions ? `${d.matched}/${d.decisions}` : '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel ai-panel">
            <div className="panel-head">
              <span className="eyebrow">AI 教练 · 全局分析（DeepSeek）</span>
              <span className="eyebrow">{ai.settings.apiKey ? 'API Key 已填（本机）' : '未填 API Key'}</span>
            </div>
            <AiKeyPanel
              settings={ai.settings}
              onChange={ai.setSettings}
              onSave={ai.saveKey}
              note="与复盘页共用同一个 Key（只存在本机 localStorage）· 模型 deepseek-flash。填好 Key 后，选「某一局」或「若干局」开始分析。"
            />
            <div className="ai-actions">
              <div className="ai-action">
                <span className="eyebrow">某一局</span>
                <select
                  className="select"
                  aria-label="选择一局"
                  value={gamePick}
                  onChange={(e) => setGamePick(Number(e.target.value))}
                >
                  {gamesNewest.map((g, i) => (
                    <option key={g.id} value={i}>
                      {g.mode === 'full' ? '完整一局' : '单副快速'} · {fmtTime(g.startedAt)} · {g.records.length} 副{g.winner !== null ? ` · ${TEAM_LABEL[g.winner]}胜` : ''}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={analyzeGame}
                  disabled={ai.busy || gamesNewest.length === 0}
                >
                  AI 分析这一局
                </button>
              </div>
              <div className="ai-action">
                <span className="eyebrow">若干局</span>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={analyzeMulti}
                  disabled={ai.busy || store.history.length === 0}
                >
                  AI 分析若干局（最近 {store.history.length} 副）
                </button>
              </div>
            </div>
          </section>

          <AiResultPanel
            busy={ai.busy}
            error={ai.error}
            output={ai.output}
            onStop={ai.stop}
            onClear={ai.clear}
            outRef={ai.outRef}
            busyText="DeepSeek（deepseek-flash）正在分析整局 / 多局…"
          />
        </>
      )}

      <section className="panel">
        <div className="panel-head">
          <span className="eyebrow">设置</span>
          <span className="eyebrow">SETTINGS</span>
        </div>
        <label className="pad-setting">
          <span className="pad-setting-label">
            页面侧边距
            <span className="pad-setting-sub">防手机刘海 / 挖孔遮挡；横版全屏打牌时同样生效</span>
          </span>
          <select
            className="select narrow"
            aria-label="页面侧边距"
            value={sidePad}
            onChange={(e) => onSidePad(Number(e.target.value))}
          >
            <option value={0}>默认</option>
            {SIDE_PAD_OPTIONS.map((v) => (
              <option key={v} value={v}>{v}px</option>
            ))}
          </select>
        </label>
      </section>
    </main>
  );
}
