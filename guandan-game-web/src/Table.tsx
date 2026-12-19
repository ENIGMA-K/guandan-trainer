// 牌桌视图：座位 / 出牌区 / 手牌 / 进贡面板 / 结算面板

import type { Card } from '../../guandan-core/src/types';
import type { DealState, GameMode, GameState, PlayRecord, Seat, TributeState } from '../../guandan-core/src/game/types';
import { CardsStack, HandCardButton } from './CardView';
import {
  COMBO_LABEL, LEVEL_OPTIONS, RANK_NAME, SEAT_NAME, SEAT_POS, TEAM_LABEL,
  levelLabel, seatLabel, sortForDisplay,
} from './labels';

export interface TableProps {
  readonly game: GameState;
  readonly selected: ReadonlySet<string>;
  readonly message: string | null;
  readonly hintText: string | null;
  readonly onToggle: (id: string) => void;
  readonly onClearSelect: () => void;
  readonly onPlay: () => void;
  readonly onPass: () => void;
  readonly onHint: () => void;
  readonly onReturn: () => void;
  readonly onNextDeal: () => void;
  readonly onRestart: () => void;
  readonly onNewGame: (mode: GameMode, singleLevel?: number) => void;
  readonly onGoReplay: () => void;
}

export default function Table(p: TableProps) {
  const { game } = p;
  const phase = game.phase;
  const deal = game.deal;
  const tribute = game.tribute;
  const level = deal?.level ?? tribute?.level ?? game.levels[game.levelOwner];

  const hand: readonly Card[] = phase === 'tribute' && tribute
    ? tribute.hands[0]
    : deal
      ? deal.hands[0]
      : [];
  const displayHand = sortForDisplay(hand, level);

  const isMyPlayTurn = phase === 'playing' && !!deal && deal.turn === 0;
  const isMyReturn = phase === 'tribute' && !!tribute && tribute.pendingReturns[0]?.from === 0;
  const selectedCount = p.selected.size;

  const changeMode = (mode: GameMode): void => p.onNewGame(mode);
  const changeSingleLevel = (v: string): void =>
    p.onNewGame('single', v === 'random' ? undefined : Number(v));

  return (
    <>
      <div className="panel table-panel">
        <div className="panel-head">
          <span className="eyebrow">
            第 {game.dealNo} 副 · 级牌 {levelLabel(level)} · {game.mode === 'full' ? '完整一局' : '单副快速'}
          </span>
          <div className="toolbar">
            <select
              aria-label="模式"
              className="select"
              value={game.mode}
              onChange={(e) => changeMode(e.target.value as GameMode)}
            >
              <option value="full">完整一局（2 → 过 A）</option>
              <option value="single">单副快速</option>
            </select>
            {game.mode === 'single' && (
              <select
                aria-label="级牌"
                className="select narrow"
                value={game.singleLevel === null ? 'random' : String(game.singleLevel)}
                onChange={(e) => changeSingleLevel(e.target.value)}
              >
                <option value="random">级牌 随机</option>
                {LEVEL_OPTIONS.map((lv) => (
                  <option key={lv} value={lv}>级牌 {levelLabel(lv)}</option>
                ))}
              </select>
            )}
            <button type="button" className="btn btn-ghost" onClick={p.onRestart}>重新开始</button>
          </div>
        </div>

        <div className="question-meta">
          <span className="meta-chip">我方级数 <b>{levelLabel(game.levels[0])}</b></span>
          <span className="meta-chip">对方级数 <b>{levelLabel(game.levels[1])}</b></span>
          {game.mode === 'full' && (
            <span className="meta-chip accent">打级方 {TEAM_LABEL[game.levelOwner]}</span>
          )}
          {deal && <span className="meta-chip">第 <b>{deal.trickNo}</b> 圈</span>}
          {deal && deal.finished.length > 0 && (
            <span className="meta-chip gold">
              {deal.finished.map((s, i) => `${RANK_NAME[i]} ${seatLabel(s)}`).join(' · ')}
            </span>
          )}
        </div>

        {phase === 'tribute' && tribute ? (
          <TributeBoard tribute={tribute} />
        ) : deal ? (
          <Board deal={deal} level={level} />
        ) : null}
      </div>

      <div className="panel hand-panel">
        <div className="panel-head">
          <span className="eyebrow">
            {phase === 'tribute'
              ? `还贡 · 你的手牌 ${hand.length} 张`
              : `你的手牌 · ${hand.length} 张`}
          </span>
          {isMyPlayTurn && <span className="eyebrow accent">轮到你</span>}
          {isMyReturn && <span className="eyebrow accent">请选择要还贡的牌</span>}
        </div>

        <div className="hand stack" aria-label="你的手牌">
          {displayHand.map((c) => (
            <HandCardButton
              key={c.id}
              card={c}
              level={level}
              selected={p.selected.has(c.id)}
              disabled={!(isMyPlayTurn || isMyReturn)}
              onClick={() => p.onToggle(c.id)}
            />
          ))}
        </div>

        {phase === 'tribute' ? (
          <div className="actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={p.onReturn}
              disabled={!isMyReturn || selectedCount !== 1}
            >
              还贡
            </button>
            <button type="button" className="btn btn-ghost" onClick={p.onClearSelect} disabled={selectedCount === 0}>
              清空选择
            </button>
            <span className="action-hint">
              还贡只能选牌点 10（含）以下的牌；若全都大于 10，则只能还最小的一张
            </span>
          </div>
        ) : (
          <div className="actions">
            <button
              type="button"
              className="btn btn-primary"
              onClick={p.onPlay}
              disabled={!isMyPlayTurn || selectedCount === 0}
            >
              出牌
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              onClick={p.onPass}
              disabled={!isMyPlayTurn || !deal?.lastPlay}
            >
              过牌
            </button>
            <button type="button" className="btn btn-ghost" onClick={p.onHint} disabled={!isMyPlayTurn}>
              提示
            </button>
            <button type="button" className="btn btn-ghost" onClick={p.onClearSelect} disabled={selectedCount === 0}>
              清空选择
            </button>
            <span className="action-hint">点手牌选中 → 出牌 / 过牌</span>
          </div>
        )}

        {p.message && <p className="warn-line">{p.message}</p>}
        {!p.message && p.hintText && <p className="hint-line">{p.hintText}</p>}
      </div>

      {game.result && (phase === 'deal-end' || phase === 'game-end') && (
        <ResultPanel
          game={game}
          onNextDeal={p.onNextDeal}
          onRestart={p.onRestart}
          onNewGame={p.onNewGame}
          onGoReplay={p.onGoReplay}
        />
      )}
    </>
  );
}

const SEAT_ORDER: readonly Seat[] = [0, 1, 2, 3];

/** 本圈里该座位最近的一次动作（出牌 / 过牌）；本圈尚未行动 → null */
function trickActionOf(deal: DealState, seat: Seat): PlayRecord | null {
  for (let i = deal.records.length - 1; i >= 0; i--) {
    const r = deal.records[i];
    if (r.trickNo !== deal.trickNo) break;
    if (r.seat === seat) return r;
  }
  return null;
}

function SeatBox({ seat, deal }: { seat: Seat; deal: DealState }) {
  const count = deal.hands[seat].length;
  const active = !deal.ended && deal.turn === seat;
  const finishedIdx = deal.finished.indexOf(seat);
  return (
    <div className={`seat-box${active ? ' active' : ''}${finishedIdx >= 0 ? ' done' : ''}`}>
      <div className="seat-head">
        <span className="seat-name">{SEAT_NAME[seat]}</span>
        <span className="seat-pos">{SEAT_POS[seat]}</span>
      </div>
      <div className="seat-count">
        {finishedIdx >= 0 ? (
          <b>{RANK_NAME[finishedIdx]}</b>
        ) : (
          <>
            <b>{count}</b> 张
            {count <= 10 && <span className="seat-report">报牌</span>}
          </>
        )}
      </div>
    </div>
  );
}

/** 本圈出牌：四家同时展示（出牌 → 牌面，过牌 → 不出；待压的一家高亮） */
function Board({ deal, level }: { deal: DealState; level: number }) {
  const trickActs = SEAT_ORDER.map((s) => ({ seat: s, rec: trickActionOf(deal, s) }));
  const hasAny = trickActs.some((t) => t.rec !== null);
  return (
    <div className="table-grid">
      <div className="seat-slot slot-top"><SeatBox seat={2} deal={deal} /></div>
      <div className="seat-slot slot-left"><SeatBox seat={3} deal={deal} /></div>
      <div className="trick-zone">
        {hasAny && (
          <div className="trick-log" aria-label="本圈各家出牌">
            {trickActs.map(({ seat, rec }) => {
              const isTop = rec?.kind === 'play' && deal.lastPlay?.seat === seat;
              return (
                <div key={seat} className={`trick-item${isTop ? ' top' : ''}`}>
                  <div className="trick-item-head">
                    <span className="trick-item-seat">{SEAT_NAME[seat]}</span>
                    {isTop && rec?.combo && (
                      <span className="trick-item-type">{COMBO_LABEL[rec.combo.type]}</span>
                    )}
                  </div>
                  {rec === null ? (
                    <span className="trick-item-none">—</span>
                  ) : rec.kind === 'pass' ? (
                    <span className="trick-item-pass">不出</span>
                  ) : (
                    <CardsStack cards={rec.cards ?? []} level={level} />
                  )}
                </div>
              );
            })}
          </div>
        )}
        {!deal.lastPlay && (
          <div className="trick-empty">
            {deal.ended ? '本副结束' : `第 ${deal.trickNo} 圈 · ${seatLabel(deal.turn)} 领出`}
          </div>
        )}
      </div>
      <div className="seat-slot slot-right"><SeatBox seat={1} deal={deal} /></div>
      <div className="seat-slot slot-bottom"><SeatBox seat={0} deal={deal} /></div>
    </div>
  );
}

function TributeBoard({ tribute }: { tribute: TributeState }) {
  const rec = tribute.record;
  return (
    <div className="tribute-board">
      <div className="tribute-title">
        {rec.kind === 'anti' ? '抗贡' : rec.kind === 'single' ? '单贡' : '双贡'}
      </div>
      {rec.gifts.length > 0 && (
        <ul className="tribute-list">
          {rec.gifts.map((g, i) => (
            <li key={`g${i}`}>
              <span className="tribute-flow">{seatLabel(g.from)} → {seatLabel(g.to)}</span>
              <span className="tribute-op">进贡</span>
              <CardsStack cards={[g.card]} level={tribute.level} />
            </li>
          ))}
        </ul>
      )}
      {rec.returns.length > 0 && (
        <ul className="tribute-list">
          {rec.returns.map((r, i) => (
            <li key={`r${i}`}>
              <span className="tribute-flow">{seatLabel(r.from)} → {seatLabel(r.to)}</span>
              <span className="tribute-op">还贡</span>
              <CardsStack cards={[r.card]} level={tribute.level} />
            </li>
          ))}
        </ul>
      )}
      <p className="tribute-note">
        {rec.kind === 'anti'
          ? `抗贡成立，不进贡：由 ${seatLabel(rec.leaderAfter)} 领出。`
          : `还贡完成后由 ${seatLabel(rec.leaderAfter)} 领出。`}
      </p>
    </div>
  );
}

interface ResultPanelProps {
  readonly game: GameState;
  readonly onNextDeal: () => void;
  readonly onRestart: () => void;
  readonly onNewGame: (mode: GameMode, singleLevel?: number) => void;
  readonly onGoReplay: () => void;
}

function ResultPanel({ game, onNextDeal, onRestart, onNewGame, onGoReplay }: ResultPanelProps) {
  const result = game.result;
  if (!result) return null;
  const phase = game.phase;
  const winnerHead = result.order[0];
  const partnerIdx = result.order.indexOf(((winnerHead + 2) % 4) as Seat);
  const isWin = game.winner === 0;

  return (
    <div className={`panel feedback-panel ${phase === 'game-end' ? (isWin ? 'is-optimal' : 'is-invalid') : 'is-valid'}`}>
      <div className="feedback-head">
        <span className="eyebrow">本副结算</span>
        <h2>
          {phase === 'game-end'
            ? (isWin ? '过 A 成功 · 我方获胜' : '对方过 A · 本局告负')
            : '本副结束'}
        </h2>
      </div>

      <div className="order-list">
        {result.order.map((s, i) => (
          <span key={s} className={`order-chip${i === 0 ? ' first' : ''}`}>
            <b>{RANK_NAME[i]}</b> {seatLabel(s)}
          </span>
        ))}
      </div>

      {game.mode === 'full' ? (
        <p className="feedback-meta">
          {TEAM_LABEL[result.winnerTeam]} 升 <b>{result.delta}</b> 级 · 级数{' '}
          <b>{levelLabel(result.levelsBefore[result.winnerTeam])}</b> →{' '}
          <b>{levelLabel(result.levelsAfter[result.winnerTeam])}</b>
          {!result.overA && (
            <> · 下一副级牌 <b>{levelLabel(result.nextLevel)}</b>（{TEAM_LABEL[result.nextLevelOwner]} 打）</>
          )}
        </p>
      ) : (
        <p className="feedback-meta">
          {TEAM_LABEL[result.winnerTeam]} 头游 · 搭档是 {RANK_NAME[partnerIdx]}（单副模式不计级数）
        </p>
      )}

      <div className="feedback-actions">
        {phase === 'deal-end' && game.mode === 'full' && (
          <button type="button" className="btn btn-primary" onClick={onNextDeal}>下一副</button>
        )}
        {phase === 'deal-end' && game.mode === 'single' && (
          <button type="button" className="btn btn-primary" onClick={onRestart}>再来一副</button>
        )}
        {phase === 'game-end' && (
          <button type="button" className="btn btn-primary" onClick={() => onNewGame('full')}>再来一局</button>
        )}
        <button type="button" className="btn btn-ghost" onClick={onGoReplay}>看复盘 →</button>
      </div>
    </div>
  );
}
