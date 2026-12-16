# quant · A 股量化交易系统

个人自用的 A 股量化研究工具，应用入口只提供策略回测与参数稳健性分析。

说清楚：这是**一个人用的工具**，不是库、不是产品——没有版本兼容承诺，接口随需要改。

## 能做什么

- **回测引擎**（`quant/backtest/`）——撮合、下单、拒单。成本模型不是摆设：手续费、
  印花税（含 2023-08-28 那次减半、ETF 免征）、过户费、滑点；买入按 100 股整手向下取整，
  卖出时零股必须一次清掉。拒单会记录**原因**（一字板买不进、停牌、资金不足、不足一手…），
  不是静默跳过。默认按 T 日收盘决策、下一交易日开盘成交。
- **运行凭证**——每次结果都有稳定 `run_id`，记录规范化配置、实际行情指纹、交易日历、源码、
  数据覆盖区间与运行环境；可在“自检清单”页查看并导出。
- **四套策略**（`quant/strategy/`）——`buy_and_hold` / `momentum` / `diversification` /
  `equal_weight`（等权定期再平衡）。
- **组合层**（`quant/portfolio/`）——持仓、成本基础、T+1。
- **绩效分析**（`quant/analytics/`）——最大回撤（含回撤持续与修复天数）、夏普、索提诺、
  卡玛、Omega、胜率、盈亏比、VaR、相对基准、成交与拒单统计、自检清单。
- **报告**（`quant/report/`）——matplotlib 图与表，中文字体是硬需求（`report/style.py`）。
  这一层不 import streamlit，所以脚本里能单独用。
- **界面**（`quant/ui/`）——Streamlit，单次回测与参数扫描两个模式。

## 安装

```bash
.venv/Scripts/python -m pip install -r requirements.txt       # 核心：numpy / pandas / matplotlib
.venv/Scripts/python -m pip install -r requirements-dev.txt   # 跑测试：pytest
.venv/Scripts/python -m pip install -r requirements-ui.txt    # 界面：streamlit + plotly（可选，核心不依赖）
.venv/Scripts/python -m pip install -r requirements-qstock.txt # qstock 适配器（见下，本机取不到数）
```

## 运行

```bash
.venv/Scripts/python -m streamlit run quant/ui/app.py
```

工作目录不必是仓库根（`app.py` 自己把仓库根塞进 `sys.path`）。
**主题配色除外**：`.streamlit/config.toml` 只在工作目录就是仓库根时被读到
（streamlit 不往上层目录找配置）。从别处启动时配色回落到 Streamlit 默认值；
终端页眉与页面布局样式仍由 `app.py` 注入。

应用只开放一个工作区：量化研究。深色研究终端页眉下，集中完成策略配置、回测、参数稳健性扫描与结果审计。

量化页提供两个模式：

| 模式 | 用途 |
|---|---|
| **单次回测** | 配置并运行策略，查看收益、风险、基准、净值/回撤、成交明细与运行凭证。 |
| **参数扫描** | 观察结论对参数变化是否敏感；网格最高点是样本内结果，不代表未来表现。 |

标的池可切换“个股 / ETF”，下拉选项只显示名称，可多选；证券代码只在内部传给行情与回测引擎。标的名单可在标的卡内刷新。回测使用真实行情通道与本地缓存；行情浏览和模拟账户不显示在当前工作区。

## 数据从哪来

一条路：**真实行情**。零依赖（stdlib `urllib`，无第三方 SDK），通道按
**qstock → 腾讯 → 腾讯美股 → 新浪** 依次回退（美股指数是腾讯的**另一个接口**：
主接口对美股只回当天一根），取到**最近一个已收盘交易日**；落盘缓存在
`data/cache/bars`，当天内不重复联网。

**代码记不住，所以填名字也行**：标的框里可以直接写「贵州茅台」，名字当场换成
代码（取数只认代码，框里最后留的是代码）。重名的会列出候选项供选择。翻译**先查本地名称表、查不到才联网**——表是
`data/cache/names.csv`（`data/` 不进版本控制），可由脚本刷新；量化工作区没有独立的数据维护页。

★ 旧界面原来有个「数据源：合成 / 真实」的开关，**已删除**。合成源（`quant/data/synthetic.py`）
还在，但只服务测试：集成测试要的是离线、确定性、以及刻意造出来的缺口 / 一字板 /
零成交——那不是给用户点着玩的。

两条与"结果可不可信"直接相关的设计：

- **前视偏差被物理性排除**——`quant/data/portal.py` 只把光标**之前**的数据交给策略，
  策略拿不到未来的行。这不是靠自觉。
- **缺口不叫"停牌"**——判据是"交易日历上有、这份行情里没有"，而成因至少三种
  （真停牌 / 还没上市 / 通道缺失），从数据上分不出来；结果审计不把缺行情直接解释成停牌。

## 开发

```bash
.venv/Scripts/python -m pytest            # 全套，约 2 分钟
.venv/Scripts/python -m pytest tests/test_broker.py    # 单文件
```

- **联网的测试默认不跑**：它们用 `SOXA_LIVE=1` **在收集时**启用
  （`SOXA_LIVE=1 .venv/Scripts/python -m pytest tests/test_data_web_source.py`）。
- 如果调用方自己传了 `-q`（CI、编辑器插件常这么干），它会跟项目自身的 `-q` 叠成 `-qq`，
  把汇总行吃掉——加 `-o addopts=""` 覆盖掉。
- `tests/` 里手工算的极小数据集用于单元测试，合成源用于集成测试；
  `tests/reference/naive_momentum.py` 是一份独立写法的动量参照实现。

## 还没做

- **基本面 / 资金流 / 行业 / 龙虎榜 / 股东 / 问财**那一层：旧的 `lib/` 有过（qstock 的
  约 25 个端点），**已随 P10′ 一并删除**——本机的东财域名被 RST，`import qstock` 自己就联网，
  这一层在这儿实际取不到数。要用得先解决网络，或换通道。
- 真实券商执行 / 定时调度 / 实盘监控 / 打包发布 / 超出当前敏感性扫描范围的参数寻优。
- **公司行为与点时数据**：当前真实回测用前复权日线，尚无完整股息/拆并股账本、历史证券主档和历史指数成分。运行清单会明确标出价格口径；结果适合策略初筛，不能视为精确复现公司行为后的实盘收益。目标架构与实施顺序见 [`docs/backtest-system-redesign.md`](docs/backtest-system-redesign.md)。

## 旧世界

`lib/`（旧的 qstock 透传 API + 两套策略 + pyecharts 可视化）和 `test/test.py` 已在 P10′ 删除。
新旧语义的差异、以及每处差异的实测依据，记在 `docs/semantics.md`；旧实现里那些**有意保留的
行为选择**被复刻成可开关的代码放在 `quant/compat/legacy.py`。
