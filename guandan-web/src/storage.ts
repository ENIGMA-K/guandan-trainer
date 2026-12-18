export interface AttemptRecord {
  id: string;
  exerciseId: string;
  timestamp: number;
  valid: boolean;
  hands: number;
  optimalHands: number;
  gap: number;
  valueGap?: number;
  elapsedMs: number;
  isOptimal: boolean;
  errorTags: string[];
  /** 逐手评价：我的每一手是否出现在某条最优解中 */
  comboEvals?: Array<{ type: string; inOptimal: boolean }>;
}

const KEY = 'guandan-training-attempts-v1';

export function loadAttempts(): AttemptRecord[] {
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as AttemptRecord[]) : [];
  } catch {
    return [];
  }
}

export function saveAttempts(list: AttemptRecord[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(list));
  } catch {
    /* storage unavailable — 保留内存态 */
  }
}

export function clearAttempts(): void {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
}
