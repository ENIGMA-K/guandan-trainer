// 学习型 AI 权重快照：把 src/game/learnedWeights.ts 的当前权重（仅 policy 字段）
// 存为 snapshots/<name>.json（bench 互拍 / 联赛对手池用）
//
// 用法：npm run ai:snapshot -- <name>   → snapshots/<name>.json

import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { LEARNED_WEIGHTS } from '../src/game/learnedWeights';
import { savePolicyJson } from './weights-json';

function main(): void {
  const name = process.argv[2];
  if (!name) {
    console.error('用法: npm run ai:snapshot -- <name>');
    process.exit(1);
  }
  const dir = resolve(process.cwd(), 'snapshots');
  mkdirSync(dir, { recursive: true });
  const path = resolve(dir, `${name}.json`);
  savePolicyJson(path, LEARNED_WEIGHTS);
  console.log(
    `已保存快照 ${path}（hidden=${LEARNED_WEIGHTS.hidden} inputDim=${LEARNED_WEIGHTS.inputDim} stateDim=${LEARNED_WEIGHTS.stateDim}）`,
  );
}

main();
