# 掼蛋训练器（拆牌训练 + 全局训练）

深色（Sandglass 夜间风）· 横版手机适配 · 纯前端离线运行。

| 应用 | 在线访问 |
|------|---------|
| 拆牌训练器（任务 1） | https://enigma-k.github.io/guandan-trainer/ |
| 全局训练 · 可复盘（任务 2） | https://enigma-k.github.io/guandan-trainer/game/ |

## 目录

- `guandan-core/` — 纯 TypeScript 核心：规则引擎（牌型 / 级牌 / 逢人配 / 顺子原牌点）、拆牌求解器（记忆化 + 综合分 objective）、评估（控制牌 / 炸弹价值 / 牌点价值 / 回手分）、**整局规则引擎**（`src/game/`：发牌 / 出牌轮转 / 接风 / 进贡还贡抗贡 / 升级过 A / 启发式 AI / **AiView 可观测信息掩码** / **学习型 AI（DanKS 式·轻量）** / 复盘）、测试（Vitest）
- `guandan-web/` — React + Vite 拆牌练习界面：随机/锚点题、拖选分组、对比我的拆法与综合分最优/手数最少方案、逐手评价、历史曲线复盘
- `guandan-game-web/` — React + Vite 全局训练界面：完整一局（2 → 过 A）+ 单副快速模式、四人两队牌桌（你 + 搭档 AI vs 2 对手 AI）、复盘时间轴 + 逐手 AI 建议、**AI 教练**（复盘页填 DeepSeek API Key，`deepseek-flash` 做单步分析 / 整副复盘）、总览（级数曲线 / 决策一致率）、侧栏「AI 强度（三家）」：启发式（默认）/ 学习型（DanKS 式·实验）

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
npm test        # 规则 / 求解器 / 评估 / 整局 game / 学习型 AI 测试
```

## 学习型 AI（DanKS 式·轻量）

```bash
cd guandan-core
npm run ai:kscb-bc -- --matches 1305 --hidden 128 --epochs 1 --batch 4 --lr 0.003 --seed 1   # ① KSCB 全量人类 BC（~23 min）
npm run ai:train -- --init current --bc-deals 0 --algo ppo --epochs 5 --clip 0.2 --lambda 0.95 --lr 0.0015 --deals 50000 --batch 16 --seed 1   # ② PPO 50k
npm run ai:train -- --init current --bc-deals 0 --algo reinforce --deals 20000 --seed 1        # ③ 自博弈 REINFORCE（特征升级后）
npm run ai:train -- --init current --bc-deals 0 --algo ppo --epochs 5 --clip 0.2 --lambda 0.95 --lr 0.0015 --deals 25000 --batch 16 --seed 1   # ④ 拆牌价值特征 PPO 25k → 86.13%
npm run ai:bench -- --deals 1600            # ⑤ 同 seed 单副对拍：学习型队 vs 启发式队（seed 900000）
npm run ai:bench -- --deals 1600 --old snapshots/r3-s3.json   # 新旧互拍（D/E 配置）
npm run ai:bench -- --deals 400 --pimc      # PIMC 残局（R4-S3 · 负结果 · 默认不接入）
npm run ai:snapshot -- <name>               # 当前权重 → snapshots/<name>.json
# 联赛：--league snapshots --league-frac 0.45 --opp-heuristic 0.15 --curriculum 1 --snap-every 5000 --deals 30000
# 其它：--lr-cosine 0 ｜ --algo ppo --epochs 5 --clip 0.2 --lambda 0.95 ｜ --hidden 128
```

- 模型：候选条件化 MLP（61 → 128 → 1）+ 价值 MLP（32 → 32 → 1）（9154 参数）；候选 = 启发式先验 top-K（K=32，每牌型保底）+（跟牌时）过牌
- 特征：状态 33 维 + 候选 28 维（精确手数 + 拆牌价值 solve ≤12 张 · 记牌 unseen 统计 · 控制牌/终局信号 · 公开 history 派生）
- AI 只看 `AiView`（自己手牌 / 待压牌 / 四家余牌数 / 已出完顺序 / 已出牌 played / 公开逐手动作 history + 级牌）—— 声明见 `wiki/synthesis/学习型AI-DanKS式-轻量.md`
- 对拍启发式 ~86%（seed 900000 · 1600 副 · 合并 n=3200）；网页侧栏「AI 强度（三家）」切换：启发式（默认）/ 学习型（可勾选位次：1 下家 / 2 搭档 / 3 上家）；复盘建议与提示为学习型

## 部署

推送到 `main` 后由 `.github/workflows/deploy.yml` 自动构建：拆牌训练发布在站点根路径，全局训练挂在 `/game/` 子路径。
