// 学习型 AI 策略权重的 JSON 快照 IO（bench 互拍 / 联赛对手池用）
// 只含策略头（候选打分 MLP）：{format, hidden, inputDim, stateDim, w1, b1, w2, b2}
// 不要求 value 头字段 —— 第 2 轮（r2）权重没有 value 字段也能读；多余字段忽略。

import { readFileSync, writeFileSync } from 'node:fs';
import type { LearnedPolicy } from '../src/game/aiLearned';

export const POLICY_JSON_FORMAT = 'guandan-policy-v1';

function checkNumberArray(v: unknown, len: number, name: string): number[] {
  if (!Array.isArray(v) || v.length !== len) {
    throw new Error(`权重 JSON 字段 ${name} 长度不符（期望 ${len}）`);
  }
  for (const x of v) {
    if (typeof x !== 'number' || !Number.isFinite(x)) {
      throw new Error(`权重 JSON 字段 ${name} 含非数值`);
    }
  }
  return v as number[];
}

/** 写出策略权重 JSON（仅 policy 字段） */
export function savePolicyJson(path: string, w: LearnedPolicy): void {
  const obj = {
    format: POLICY_JSON_FORMAT,
    hidden: w.hidden,
    inputDim: w.inputDim,
    stateDim: w.stateDim,
    w1: w.w1,
    b1: w.b1,
    w2: w.w2,
    b2: w.b2,
  };
  writeFileSync(path, JSON.stringify(obj), 'utf8');
}

/** 读入策略权重 JSON（校验 format / 维度 / 长度；忽略 value 等额外字段） */
export function loadPolicyJson(path: string): LearnedPolicy {
  const raw = JSON.parse(readFileSync(path, 'utf8')) as Record<string, unknown>;
  if (raw.format !== POLICY_JSON_FORMAT) {
    throw new Error(`权重 JSON format 不符: ${String(raw.format)}`);
  }
  const hidden = raw.hidden;
  const inputDim = raw.inputDim;
  const stateDim = raw.stateDim;
  if (typeof hidden !== 'number' || typeof inputDim !== 'number' || typeof stateDim !== 'number') {
    throw new Error('权重 JSON 缺 hidden / inputDim / stateDim');
  }
  const w1 = checkNumberArray(raw.w1, hidden * inputDim, 'w1');
  const b1 = checkNumberArray(raw.b1, hidden, 'b1');
  const w2 = checkNumberArray(raw.w2, hidden, 'w2');
  if (typeof raw.b2 !== 'number' || !Number.isFinite(raw.b2)) {
    throw new Error('权重 JSON 字段 b2 非数值');
  }
  return { hidden, inputDim, stateDim, w1, b1, w2, b2: raw.b2 };
}
