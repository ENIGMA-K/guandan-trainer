# 掼蛋拆牌训练器

深色（Sandglass 夜间风）· 横版手机适配 · 纯前端离线运行。

**在线访问**：https://enigma-k.github.io/guandan-trainer/

## 目录

- `guandan-core/` — 纯 TypeScript 核心：规则引擎（牌型 / 级牌 / 逢人配 / 顺子原牌点）、拆牌求解器（记忆化 + 综合分 objective）、评估（控制牌 / 炸弹价值 / 牌点价值 / 回手分）、测试（Vitest）
- `guandan-web/` — React + Vite 练习界面：随机/锚点题、拖选分组、对比我的拆法与综合分最优/手数最少方案、逐手评价、历史曲线复盘

## 本地开发

```bash
cd guandan-web
npm install
npm run dev      # http://127.0.0.1:5173
npm run build
```

## 测试

```bash
cd guandan-core
npm install
npm test
```

## 部署

推送到 `main` 后由 `.github/workflows/deploy.yml` 自动构建并发布到 GitHub Pages。
