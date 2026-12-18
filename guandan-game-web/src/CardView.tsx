// 牌面小组件：王冠/月星 SVG、mini 牌面、手牌按钮

import type { Card } from '../../guandan-core/src/types';
import { isRedCard, rankLabel, sortForDisplay, suitSymbol } from './labels';

export function JokerArt({ big }: { big: boolean }) {
  if (big) {
    return (
      <svg className="joker-art" viewBox="0 0 64 64" aria-hidden="true">
        <path d="M10 46 L7 22 L21 33 L32 12 L43 33 L57 22 L54 46 Z" fill="currentColor" />
        <rect x="10" y="48" width="44" height="5" rx="2.5" fill="currentColor" />
        <circle cx="32" cy="10" r="3.5" fill="currentColor" />
        <circle cx="7" cy="19" r="3" fill="currentColor" />
        <circle cx="57" cy="19" r="3" fill="currentColor" />
      </svg>
    );
  }
  return (
    <svg className="joker-art" viewBox="0 0 64 64" aria-hidden="true">
      <path d="M42 10 A22 22 0 1 0 54 44 A16 16 0 1 1 42 10 Z" fill="currentColor" />
      <path d="M48 20 L50.5 26 L56.5 26.5 L52 30.5 L53.5 36.5 L48 33 L42.5 36.5 L44 30.5 L39.5 26.5 L45.5 26 Z" fill="currentColor" opacity="0.9" />
    </svg>
  );
}

export function MiniFace({ suit, rank, wild }: { suit: string; rank: number; wild?: boolean }) {
  if (wild) return <span className="card mini2 wildface">配</span>;
  const isJoker = suit === 'joker';
  const red = suit === 'heart' || suit === 'diamond';
  return (
    <span className={`card mini2${red ? ' red' : ''}${isJoker ? ' joker' : ''}`}>
      {isJoker ? <span className="card-joker">{rankLabel(rank)}</span> : (
        <>
          <span className="card-rank">{rankLabel(rank)}</span>
          <span className="card-suit">{suitSymbol(suit)}</span>
        </>
      )}
    </span>
  );
}

/** 一排堆叠的小牌（出牌区 / 复盘用） */
export function CardsStack({ cards, level }: { cards: readonly Card[]; level: number }) {
  const sorted = sortForDisplay(cards, level);
  return (
    <div className="combo-cards-stack">
      {sorted.map((c) => (
        <MiniFace
          key={c.id}
          suit={c.suit}
          rank={c.rank}
          wild={c.suit === 'heart' && c.rank === level}
        />
      ))}
    </div>
  );
}

export interface HandCardButtonProps {
  readonly card: Card;
  readonly level: number;
  readonly selected: boolean;
  readonly disabled?: boolean;
  readonly onClick: () => void;
}

/** 手牌按钮（点选） */
export function HandCardButton({ card, level, selected, disabled, onClick }: HandCardButtonProps) {
  const red = isRedCard(card);
  const wild = card.suit === 'heart' && card.rank === level;
  const isJoker = card.suit === 'joker';
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={selected}
      disabled={disabled}
      className={`card${red ? ' red' : ''}${wild ? ' wild' : ''}${isJoker ? ' joker' : ''}${selected ? ' selected' : ''}`}
    >
      {isJoker ? (
        <>
          <JokerArt big={card.rank === 16} />
          <span className="card-joker">{rankLabel(card.rank)}</span>
        </>
      ) : (
        <>
          <span className="card-rank">{rankLabel(card.rank)}</span>
          <span className="card-suit">{suitSymbol(card.suit)}</span>
        </>
      )}
      {wild && <span className="wild-tag">配</span>}
    </button>
  );
}
