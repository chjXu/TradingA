# quant · A 股量化回测

个人自用的 A 股回测工具：给一组标的和一组参数，跑一遍策略，看净值、回撤、成交和拒单。

说清楚：这是**一个人用的工具**，不是库、不是产品——没有版本兼容承诺，接口随需要改。

## 能做什么

- **回测引擎**（`quant/backtest/`）——撮合、下单、拒单。成本模型不是摆设：手续费、
  印花税（含 2023-08-28 那次减半、ETF 免征）、过户费、滑点；买入按 100 股整手向下取整，
  卖出时零股必须一次清掉。拒单会记录**原因**（一字板买不进、停牌、资金不足、不足一手…），
  不是静默跳过。
- **四套策略**（`quant/strategy/`）——`buy_and_hold` / `momentum` / `diversification` /
  `equal_weight`（等权定期再平衡）。
- **组合层**（`quant/portfolio/`）——持仓、成本基础、T+1。
- **绩效分析**（`quant/analytics/`）——最大回撤（含回撤持续与修复天数）、夏普、索提诺、
  卡玛、Omega、胜率、盈亏比、VaR、相对基准、成交与拒单统计、自检清单。
- **报告**（`quant/report/`）——matplotlib 图与表，中文字体是硬需求（`report/style.py`）。
  这一层不 import streamlit，所以脚本里能单独用。
- **界面**（`quant/ui/`）——Streamlit，三个模式见下。

## 安装

```bash
.venv/Scripts/python -m pip install -r requirements.txt       # 核心：numpy / pandas / matplotlib
.venv/Scripts/python -m pip install -r requirements-dev.txt   # 跑测试：pytest
.venv/Scripts/python -m pip install -r requirements-ui.txt    # 界面：streamlit（可选，核心不依赖）
.venv/Scripts/python -m pip install -r requirements-qstock.txt # qstock 适配器（见下，本机取不到数）
```

## 运行

```bash
.venv/Scripts/python -m streamlit run quant/ui/app.py
```

工作目录不必是仓库根（`app.py` 自己把仓库根塞进 `sys.path`）。
**配色除外**：`.streamlit/config.toml` 只在工作目录就是仓库根时被读到
（streamlit 不往上层目录找配置）。从别处启动时配色回落到出厂值，页面的
间距 / 卡片 / 标题那些骨架样式照样生效——它们在 `app.py` 里注入。

三个模式：

| 模式 | 干什么 |
|---|---|
| **单次回测** | 配置 → 运行 → 看结果：净值、回撤、月度收益、成交明细、拒单原因分布 |
| **参数扫描** | 一个参数轴各跑一遍完整回测，看结论稳不稳（不是搜索最优，是看敏感性） |
| **数据浏览** | 不跑策略，只看这份行情本身：缺口、涨跌停一字板、零成交都画在 K 线上 |

## 数据从哪来

一条路：**真实行情**。零依赖（stdlib `urllib`，无第三方 SDK），通道按
**qstock → 腾讯 → 新浪** 依次回退，取到**最近一个已收盘交易日**；落盘缓存在
`data/cache/bars`，当天内不重复联网。

**代码记不住，所以填名字也行**：标的框里可以直接写「贵州茅台」，名字当场换成
代码（取数只认代码，框里最后留的是代码）。重名的（沪深300ETF 有 4 只）会列出来
让你点，不替你挑。翻译**先查本地名称表、查不到才联网**——表是
`data/cache/names.csv`（`data/` 不进版本控制），点侧栏「刷新名称表」建一份，
之后断网也认得出名字。表只增不删、不会自动过期，所以界面上写着它的日期。

★ 侧栏原来有个「数据源：合成 / 真实」的开关，**已删除**。合成源（`quant/data/synthetic.py`）
还在，但只服务测试：集成测试要的是离线、确定性、以及刻意造出来的缺口 / 一字板 /
零成交——那不是给用户点着玩的。

两条与"结果可不可信"直接相关的设计：

- **前视偏差被物理性排除**——`quant/data/portal.py` 只把光标**之前**的数据交给策略，
  策略拿不到未来的行。这不是靠自觉。
- **缺口不叫"停牌"**——判据是"交易日历上有、这份行情里没有"，而成因至少三种
  （真停牌 / 还没上市 / 通道缺失），从数据上分不出来，所以浏览页说的是
  「数据缺口（成因未知）」。

## 开发

```bash
.venv/Scripts/python -m pytest            # 全套，约 3.5 分钟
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
- **交互式 K 线**：旧的 `lib/visualization/` 用 pyecharts 画可缩放 K 线，现在只有 matplotlib
  静态图。
- 实盘 / 定时调度 / 打包发布 / 任何形式的参数寻优（现在只有敏感性扫描）。
- 参数扫描接真实数据、不复权与后复权选项、浏览页的十字光标与导 CSV。

## 旧世界

`lib/`（旧的 qstock 透传 API + 两套策略 + pyecharts 可视化）和 `test/test.py` 已在 P10′ 删除。
新旧语义的差异、以及每处差异的实测依据，记在 `docs/semantics.md`；旧实现里那些**有意保留的
行为选择**被复刻成可开关的代码放在 `quant/compat/legacy.py`。
