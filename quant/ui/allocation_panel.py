"""多 ETF 滚动验证与固定再平衡。只读本地快照，提交表单后才计算。"""
from datetime import datetime
from io import BytesIO
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import streamlit as st

from ..analytics.research import cash_flows
from ..exceptions import QuantError
from ..strategy.allocation import check_weights
from . import allocation_study as study, keys, presets

NAMES = [presets.ASSET_DEFAULT_NAMES[c] for c in study.CODES]
PRIMARY = "主验证"
PRESETS = {"primary": PRIMARY, "train126": "短训练期", "lag5": "净值延后 5 日",
           "slip10": "滑点 10 基点", "cash100k": "本金 10 万元",
           "expanded": "探索 · 加入 24% 波动目标",
           "expanded_train126": "探索 · 短训练期", "expanded_lag5": "探索 · 净值延后 5 日",
           "expanded_slip10": "探索 · 滑点 10 基点", "expanded_cash100k": "探索 · 本金 10 万元"}


def open_primary():
    """从策略库明确载入主验证，不沿用上次浏览的探索性记录。"""
    st.session_state[keys.PENDING_LOAD] = {
        keys.NAV: "回测", keys.MODE: presets.MODE_VALIDATE,
        keys.VALIDATION_STRATEGY: presets.ALLOCATION_STRATEGY,
        keys.ARCHIVED: None, "alloc_cached_run": PRIMARY,
    }


def _results(root):
    info = pd.read_csv(root / "settings.csv").iloc[0]
    table = pd.read_csv(root / "comparison.csv")
    nav = pd.read_csv(root / "nav.csv", parse_dates=["date"]).set_index("date")
    folds = pd.read_csv(root / "folds.csv")
    positions = pd.read_csv(root / "weights.csv")
    end = positions.iloc[-1]
    if info.get("candidates", 24) > 24:
        st.info("加入 24% 波动目标的研究复用了主验证区间，仍需新行情检验。")
    st.caption(f"本地快照 · {nav.index[0]:%Y-%m-%d} 至 {nav.index[-1]:%Y-%m-%d} · {len(nav)} 个交易日　"
               f"训练 {int(info.train)} 日 / 验证 {int(info.test)} 日　"
               f"净值延迟 {int(info.lag)} 日　滑点 {info.slippage:g} 基点　本金 {info.capital:,.0f} 元")
    pct = st.column_config.NumberColumn(format="percent")
    st.dataframe(table[["方案", "累计收益", "最大回撤", "夏普", "平均仓位", "成交", "成本"]],
                 hide_index=True, width="stretch", column_config={
                     "累计收益": pct, "最大回撤": pct, "平均仓位": pct,
                     "夏普": st.column_config.NumberColumn(format="%.2f"),
                     "成本": st.column_config.NumberColumn("成本（元）", format="%.2f")})
    if table.loc[table["方案"] == study.DYNAMIC, "最大回撤"].iloc[0] < -.1:
        st.warning("本次多 ETF 验证期的最大回撤超过了 10%。")
    if (root / "rejections.csv").is_file():
        rejected = pd.read_csv(root / "rejections.csv")
        if not rejected.empty:
            st.caption(f"多 ETF 方案有 {len(rejected)} 笔未成交，已按实际模拟成交计算收益。"
                       f"首笔原因是{rejected.reason.iloc[0]}。")
    plot = st.segmented_control("对照曲线", ["累计收益", "回撤"], default="累计收益",
                                required=True, key="alloc_plot")
    series = nav if plot == "累计收益" else nav / nav.cummax()
    st.line_chart((series - 1) * 100, y_label=f"{plot}（%）", x_label="日期", height=260)
    with st.expander("逐窗选参及收益"):
        fields = {"test_start": "验证起始", "test_end": "验证截止", "qualified": "合格数",
                  "days": "动量天数", "count": "最多持有", "vol_pct": "波动目标（%）",
                  "test_return": "收益", "test_drawdown": "窗内回撤"}
        st.dataframe(folds[list(fields)].rename(columns=fields), hide_index=True,
                     column_config={"收益": pct, "窗内回撤": pct})
        st.caption("没有合格参数时持现金，数字显示为 0。窗内回撤从窗口开始重新计峰值，全期回撤连续计算。")
    with st.expander("持仓变化及研究明细"):
        base = [float(info[c]) for c in study.CODES]
        first = pd.Series([*base, 1 - sum(base)])
        last = pd.Series([float(end[c]) for c in (*study.CODES, "现金")])
        frame = pd.DataFrame({"资产": [*NAMES, "现金"], "输入权重": first,
                              "平均权重": positions[[*study.CODES, "现金"]].mean().to_numpy(), "期末权重": last,
                              "变化（百分点）": (last - first) * 100})
        if (root / "fills.csv").is_file():
            fills = pd.read_csv(root / "fills.csv", dtype={"code": str})
            flows = cash_flows(fills).groupby(fills.code).sum()
            final = nav[study.DYNAMIC].iloc[-1]
            pnl = [flows.get(c, 0.) / info.capital + end[c] * final for c in study.CODES]
            if abs(sum(pnl) - (final - 1)) > 1e-7:
                raise ValueError("本地成交与净值不一致，请重新验证。")
            frame["收益贡献（百分点）"] = [v * 100 for v in pnl] + [0.]
        points = st.column_config.NumberColumn(format="%+.2f")
        st.dataframe(frame, hide_index=True, column_config={"输入权重": pct, "平均权重": pct, "期末权重": pct,
                     "变化（百分点）": points, "收益贡献（百分点）": points})
        st.caption("变化按历史期末回测账户与输入权重之差计算，不能直接用作当前调仓指令。")
        data = BytesIO()
        with ZipFile(data, "w", ZIP_DEFLATED) as bundle:
            for csv in sorted(root.glob("*.csv")):
                bundle.write(csv, csv.name)
        st.download_button("下载本次研究（含输入占比、逐日权重、成交与训练明细）", data.getvalue(),
                           "multi-etf.zip", "application/zip", on_click="ignore")


def _panel():
    home = study.ROOT
    # 即使只有探索或历史记录，也保留主验证的独立入口和 24 组默认值。
    records = {PRIMARY: None}
    records.update({label: home / key for key, label in PRESETS.items()
                    if (home / key / "settings.csv").is_file()})
    history = sorted((home / "history").glob("*/settings.csv"), reverse=True)
    records.update({f"自定义 · {p.parent.name}": p.parent for p in history})
    if "alloc_open_next" in st.session_state:
        st.session_state["alloc_cached_run"] = st.session_state.pop("alloc_open_next")
    if st.session_state.get("alloc_cached_run") not in records:
        st.session_state.pop("alloc_cached_run", None)
    selected = st.selectbox("本地验证记录", list(records), key="alloc_cached_run", persist_state="session")
    record = records[selected]
    use_expanded = False
    if record:
        prior = pd.read_csv(record / "settings.csv").iloc[0]
        weights = [float(prior[c]) for c in study.CODES]
        capital = float(prior.capital)
        count = prior.get("candidates", len(study.GRID))
        use_expanded = count > len(study.GRID)
        if selected == PRIMARY and (count, prior.train, prior.test, prior.lag, prior.slippage) != (
                len(study.GRID), 252, 63, 3, 2):
            st.warning("主验证缓存的参数不匹配，仅载入期初持仓和本金，请重新验证。")
            record = None
            use_expanded = False
    else:
        path = home / "holdings.json"
        weights = study.local_weights(path) if path.exists() else [0.] * len(NAMES)
        capital = 1_000_000.
    st.caption("每周重选正动量 ETF，按风险贡献配置。波动、市场强度、VIX、溢价和账户回撤共同限制仓位。"
               "只用训练期内回撤不超过 10% 且收益为正的参数。样本外可能超过 10%。")
    with st.form(f"allocation_form_{selected}", border=True):
        st.write("期初持仓占账户比例（%）")
        values = [col.number_input(name, 0., 100., round(w * 100, 6), .1, format="%.2f",
                                   key=f"alloc_input_{i}_{selected}")
                  for i, (col, name, w) in enumerate(zip(st.columns(5), NAMES, weights))]
        cash = st.number_input("测算本金（元）", min_value=1., value=capital, step=10000.,
                               key=f"alloc_capital_{selected}")
        expanded = st.checkbox("探索性验证 · 加入 24% 波动目标（共 36 组）",
                               value=bool(use_expanded),
                               key=f"alloc_expand_{selected}")
        st.caption("剩余部分自动留现金。提交后按 252 日训练、63 日验证、净值延后 3 日、滑点 2 基点重算。"
                   "默认比较 16% 和 20% 波动目标，共 24 组。仅保存本地研究记录，不接入交易。")
        submitted = st.form_submit_button("用此持仓运行滚动验证", type="primary")
    if submitted:
        inputs = check_weights(study.CODES, [v / 100 for v in values])
        bar = st.progress(0., "准备本地数据")
        try:
            candidates = study.EXPANDED if expanded else study.GRID
            tables = study.compare(inputs, capital=cash, candidates=candidates, progress=lambda n, total:
                                   bar.progress(n / total, f"已评估 {n} / {total} 组，随后核对全部对照"))
            name = datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f")
            folder = home / "history" / name
            study.save(tables, folder)
            st.session_state["alloc_open_next"] = f"自定义 · {name}"
            st.rerun()
        finally:
            bar.empty()
    if record:
        st.markdown(f"**已保存的验证结果 · {selected}**")
        _results(record)
    else:
        st.info("尚无匹配的主验证结果。请核对期初持仓和本金后运行滚动验证。")


def _rebalance():
    from . import rebalance

    home = study.ROOT
    folder = home / "rebalance"
    st.write("每周首个交易日收盘复核，按风险调整总仓位，五只 ETF 都保留基础比例。")
    st.caption("投资部分的基础比例　" + "　".join(
        f"{name} {w:.0%}" for name, w in zip(NAMES, rebalance.BASE)))
    st.caption("目标年化波动 20%。单只偏离账户目标达到 2 个百分点时再平衡。"
               "高溢价限制加仓，风险超限可提前减仓。回撤达 9.5% 时清仓并暂停。")
    prior = folder / "initial.csv"
    source = home / "holdings.json"
    if prior.exists():
        initial = pd.read_csv(prior).iloc[0]
        weights = [initial[c] for c in study.CODES]
        capital = float(pd.read_csv(folder / "summary.csv").iloc[0]["本金"])
    else:
        weights = study.local_weights(source) if source.exists() else [0.] * 5
        capital = 1_000_000.
    with st.form("fixed_rebalance"):
        st.write("期初持仓占账户比例（%），余款留现金")
        values = [col.number_input(name, 0., 100., round(w * 100, 6), .1, key=f"rebalance_{i}")
                  for i, (col, name, w) in enumerate(zip(st.columns(5), NAMES, weights))]
        amount = st.number_input("测算本金（元）", min_value=1., value=capital, key="rebalance_capital")
        submitted = st.form_submit_button("按固定规则回测", type="primary")
    if submitted:
        inputs = check_weights(study.CODES, [v / 100 for v in values])
        tables = rebalance.run(inputs, amount)
        study.save(tables, folder)
    if not prior.exists():
        return
    row = pd.read_csv(folder / "summary.csv").iloc[0]
    st.caption(f"本地历史回测　{row['起始']} 至 {row['截止']}　本金 {row['本金']:,.0f} 元　"
               "无自动交易，期末仓位仅供复核。")
    if row["已暂停"]:
        st.warning("历史回测已触发清仓保护，此后暂停开仓。")
    left, mid, right = st.columns(3)
    left.metric("累计收益", f"{row['累计收益']:+.2%}")
    mid.metric("最大回撤", f"{row['最大回撤']:.2%}")
    right.metric("成交笔数", int(row["成交"]))
    pos = pd.read_csv(folder / "weights.csv").iloc[-1]
    st.dataframe(pd.DataFrame({"资产": [*NAMES, "现金"],
                               "回测期末占比": [f"{pos[c]:.2%}" for c in (*study.CODES, "现金")]}),
                 hide_index=True)
    st.download_button("下载每日持仓", (folder / "weights.csv").read_bytes(),
                       "rebalance-weights.csv", "text/csv", on_click="ignore")


def render_validation():
    st.subheader(presets.STRATEGY_LABELS[presets.ALLOCATION_STRATEGY])
    try:
        _panel()
    except (QuantError, OSError, ValueError, TypeError, KeyError, IndexError, AssertionError) as exc:
        st.warning(f"请检查本地数据或输入。{exc}")


def render_rebalance():
    exp = st.expander("五只 ETF · 动态再平衡", key="allocation_panel",
                      icon=":material/account_tree:", on_change="rerun")
    if exp.open:
        with exp:
            try:
                _rebalance()
            except (QuantError, OSError, ValueError, TypeError, KeyError, IndexError, AssertionError) as exc:
                st.warning(f"请检查本地数据或输入。{exc}")
