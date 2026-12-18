#!/bin/zsh
# 掼蛋全局训练 · 一键启动（双击或 ./一键启动.command）
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v npm >/dev/null 2>&1; then
  echo "未找到 npm，请先安装 Node.js（https://nodejs.org）"
  exit 1
fi

if [ ! -d node_modules ]; then
  echo "首次运行：安装依赖（约 1 分钟）…"
  npm install --no-audit --no-fund
fi

args=(--host 127.0.0.1 --port 5174)
if [ "${1:-}" != "--no-open" ]; then
  args+=(--open)
fi

echo "启动掼蛋全局训练 → http://127.0.0.1:5174"
echo "按 Ctrl+C 停止"
exec npx vite "${args[@]}"
