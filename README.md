# 掼蛋训练器（拆牌训练 + 全局训练）

深色（Sandglass 夜间风）· 横版手机适配 · 纯前端离线运行。

| 应用 | 在线访问 |
|------|---------|
| 拆牌训练器（任务 1） | https://enigma-k.github.io/guandan-trainer/ |
| 全局训练 · 可复盘（任务 2） | https://enigma-k.github.io/guandan-trainer/game/ |

## 目录

- `guandan-core/` — 纯 TypeScript 核心：规则引擎（牌型 / 级牌 / 逢人配 / 顺子原牌点）、拆牌求解器（记忆化 + 综合分 objective）、评估（控制牌 / 炸弹价值 / 牌点价值 / 回手分）、**整局规则引擎**（`src/game/`：发牌 / 出牌轮转 / 接风 / 进贡还贡抗贡 / 升级过 A / 启发式 AI / 复盘）、测试（Vitest）
- `guandan-web/` — React + Vite 拆牌练习界面：随机/锚点题、拖选分组、对比我的拆法与综合分最优/手数最少方案、逐手评价、历史曲线复盘
- `guandan-game-web/` — React + Vite 全局训练界面：完整一局（2 → 过 A）+ 单副快速模式、四人两队牌桌（你 + 搭档 AI vs 2 对手 AI）、复盘时间轴 + 逐手 AI 建议、**AI 教练**（复盘页填 DeepSeek API Key，`deepseek-flash` 做单步分析 / 整副复盘）、总览（级数曲线 / 决策一致率）

## 本地开发

```bash
# 拆牌训练（http://127.0.0.1:5173）
cd guandan-web
npm install
npm run dev

# 全局训练（http://127.0.0.1:5174）
cd guandan-game-web
npm install
npm run dev
```

两个应用也可双击各自目录下的 `一键启动.command`（macOS）。

## 测试

```bash
cd guandan-core
npm install
npm test        # 规则 / 求解器 / 评估 / 整局 game 测试
```

## 部署

推送到 `main` 后由 `.github/workflows/deploy.yml` 自动构建：拆牌训练发布在站点根路径，全局训练挂在 `/game/` 子路径。
