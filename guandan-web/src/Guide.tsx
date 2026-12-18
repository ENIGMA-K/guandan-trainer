const BASE_ROWS: ReadonlyArray<readonly [string, string, string]> = [
  ['单张', '+1', '2..10 按面值，J=11 Q=12 K=13 A=14'],
  ['对子', '+3', '同上'],
  ['三同张', '+5', '同上'],
  ['三带对', '+7', '取三同张的牌点'],
  ['顺子', '+6', '取最大一张：A2345 → 5，10JQKA → 14'],
  ['三连对', '+9', '取最大对子'],
  ['三同连张（钢板）', '+10', '取最大三同张'],
  ['炸弹（4 张及以上）', '0', '炸弹牌点照加，另算炸弹分'],
  ['同花顺', '0', '牌点取最大一张，另算炸弹分'],
  ['四大天王', '0', '另算炸弹分 540'],
];

interface GuideProps {
  onBack: () => void;
}

/** 口算速查页：v3 价值评判的速算版 */
export default function Guide({ onBack }: GuideProps) {
  return (
    <main className="overview-shell">
      <div className="overview-head">
        <div>
          <div className="eyebrow">GUIDE · MENTAL MATH</div>
          <h2>手牌价值口算速查</h2>
        </div>
        <div className="overview-actions">
          <button type="button" className="btn btn-ghost" onClick={onBack}>← 返回训练台</button>
        </div>
      </div>

      <section className="panel">
        <div className="eyebrow">总公式</div>
        <div className="guide-formula">综合分 = 价值 − 50 × 手数</div>
        <div className="guide-formula">价值 = 组合基础 + 牌点 + 控制 + 炸弹 + 回手 − 单张碎片</div>
        <p className="guide-note">先把「每手 −50」记住；后面五项都是给「价值」加减分的。</p>
      </section>

      <section className="panel">
        <div className="panel-head">
          <span className="eyebrow">① 每手：组合基础 + 牌点</span>
          <span className="eyebrow">每手 = −50 + 基础 + 牌点</span>
        </div>
        <div className="overview-table-wrap">
          <table className="overview-table guide-table">
            <thead>
              <tr><th>牌型</th><th>基础</th><th>牌点怎么取</th></tr>
            </thead>
            <tbody>
              {BASE_ROWS.map(([type, base, rank]) => (
                <tr key={type}><td>{type}</td><td>{base}</td><td>{rank}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="guide-note">
          牌点：2..10 按面值，J=11 · Q=12 · K=13 · A=14 · 级牌=15 · 小王=16 · 大王=17。
          顺子类（顺子 / 三连对 / 钢板 / 同花顺）用原牌点：A2345 算 5，10JQKA 算 14，级牌不作 15。
        </p>
      </section>

      <section className="panel">
        <div className="panel-head"><span className="eyebrow">② 控制牌（+10 / 张）</span></div>
        <p className="guide-text">
          只有 <b>单张 / 对子 / 三同张</b> 里的大牌算：A、级牌、小王、大王，每张 <b>+10</b>。
          塞进顺子、三带对这类组合里的不算。
        </p>
      </section>

      <section className="panel">
        <div className="panel-head"><span className="eyebrow">③ 炸弹（整档加）</span></div>
        <div className="guide-chips">
          <span>4 张炸 +60</span>
          <span>5 张炸 +120</span>
          <span>同花顺 +180</span>
          <span>6 张炸 +240</span>
          <span>7 张炸 +300</span>
          <span>8 张炸 +360</span>
          <span>再往后每多 1 张 +60</span>
          <span>四大天王 +540</span>
        </div>
        <p className="guide-note">炸弹的牌点照常计（如 5555 → 牌点 5）；炸弹不作启动牌。</p>
      </section>

      <section className="panel">
        <div className="panel-head"><span className="eyebrow">④ 单张碎片（每个单张扣）</span></div>
        <div className="guide-chips">
          <span>级牌 / 王 0</span>
          <span>A −1</span>
          <span>Q K −3</span>
          <span>J −6</span>
          <span>10 −7</span>
          <span>9 −8</span>
          <span>8 −9</span>
          <span>7 −10</span>
          <span>6 −11</span>
          <span>5 −12</span>
          <span>4 −13</span>
          <span>3 −14</span>
          <span>2 −15</span>
        </div>
        <p className="guide-note">只有「单张」这个牌型才扣；对子、三同张等不算碎片。</p>
      </section>

      <section className="panel">
        <div className="panel-head"><span className="eyebrow">⑤ 回手分（最后扫一眼）</span></div>
        <ul className="guide-list">
          <li>只看<b>启动牌</b>：非炸弹、非控制牌（主牌点 &lt; A）、且不是回手牌的普通牌型。</li>
          <li>在拆法里找能压它的：同牌型同张数更大 → 加<b>牌点差</b>（4→8 = 4，4→K = 9）；或任意炸弹 → 加 <b>10 + 炸弹牌点</b>；取最大。</li>
          <li>找不到 → <b>−5</b>。</li>
          <li>同型有两手时，大的那手默认是回手牌，不再算启动（只给小的那手加回手分）。</li>
        </ul>
      </section>

      <section className="panel">
        <div className="panel-head"><span className="eyebrow">⑥ 示范：级牌 2 的 222 + AA</span></div>
        <ul className="guide-list">
          <li>手数 2 → −50 × 2 = <b>−100</b></li>
          <li>222（三同张）：基础 5 + 牌点 15（级牌）+ 控制 3×10 = <b>+50</b></li>
          <li>AA（对子）：基础 3 + 牌点 14 + 控制 2×10 = <b>+37</b></li>
          <li>回手 0（全是控制牌，无启动牌）</li>
          <li>价值 50 + 37 = <b>87</b> → 综合分 −100 + 87 = <b>−13</b></li>
          <li>对比 222AA（三带对 1 手）：−50 + 7 + 15 = <b>−28</b> → 所以宁愿拆成 222 + AA。</li>
        </ul>
      </section>

      <section className="panel">
        <div className="panel-head"><span className="eyebrow">⑦ 速算小抄</span></div>
        <ul className="guide-list">
          <li>单张 3：−50 + 1 + 3 − 14 − 5 = −65</li>
          <li>4 张 3 炸：−50 + 0 + 3 + 60 = +13</li>
          <li>顺子 34567：−50 + 6 + 7 = −37（无回手再 −5 → −42）</li>
          <li>口诀：<b>手数先扣 50</b> · <b>基础看牌型</b> · <b>牌点看主牌</b> · <b>A 以上单/对/三 +10</b> · <b>炸弹整档 60</b> · <b>单张小牌倒扣</b> · <b>回手最后补</b>。</li>
        </ul>
      </section>
    </main>
  );
}
