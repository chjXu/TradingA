# CLAUDE.md

本文件写给在这个仓库里干活的 AI。目标只有一条：**让你第一次动手之前就拿到那些踩过坑才知道的事**。

## 这是什么

A 股量化回测框架，包名 `quant`，本机自用。Python `>=3.11`（本机 venv 是 **3.14.7**）。

**旧世界已经删除**（P10′，2026-09-13）：`lib/`（qstock 透传 API + 两套旧策略 + pyecharts 可视化）、
`test/test.py`、`scripts/legacy_probe.py`、拼错的 `requirment.txt` 都不在了。
**不要再引用它们**，也不要在注释里写"见 lib/xxx.py"。旧语义要查，看 `docs/semantics.md`
（差异的实测记录）和 `quant/compat/legacy.py`（把旧的行为选择复刻成可开关的代码）——
这是查旧行为的**唯一**认可入口。

`docs/semantics.md` 里那些数字来自那个已删除的探针，是**冻结的实测记录**，不能现场重跑。

## 命令

```bash
# 安装（核心 / 测试 / 界面；界面是可选的，核心不依赖 streamlit）
.venv/Scripts/python -m pip install -r requirements.txt requirements-dev.txt requirements-ui.txt

# 跑界面（工作目录不必是仓库根，app.py 自己把根塞进 sys.path）
.venv/Scripts/python -m streamlit run quant/ui/app.py

# 跑测试（全套约 3.5 分钟，1032 条）
.venv/Scripts/python -m pytest
.venv/Scripts/python -m pytest tests/test_broker.py -k some_name
.venv/Scripts/python -m pytest -o addopts="" -rs        # 见下面「-q 叠加」那条

# 联网的冒烟测试（默认不收集）
SOXA_LIVE=1 .venv/Scripts/python -m pytest tests/test_data_web_source.py
```

没有 linter、没有构建步骤、没有 CI。Commit message 写**中文**。

## 测试约定

- **零跳过是本仓库的不变量**，但要说准，否则会写错。本机基线是 **0 skipped**，
  全仓库只有三种处理"前提不成立"的方式，认清楚它们：
  - **联网 / 依赖外部服务的测试：收集时不启用，不用 skip**。`if os.environ.get("SOXA_LIVE") == "1":`
    把整个类包住，条件不满足时那个类**根本不被收集**。理由写在 `tests/test_data_web_source.py` 顶部：
    一个长期显示 skipped 的测试最后会被所有人无视。
  - **可选依赖缺失：模块级 `pytest.importorskip`**。`tests/test_ui_app.py:31` 用它替整个文件
    挡 streamlit——没装 UI 依赖时那几十条会整体 skipped，**这是设计**，不是问题。
  - **机器属性：`pytest.skip`**。只有 `tests/test_report_figures.py` 里两处，探的是本机装了哪些
    中文字体、哪个字体缺 `U+2212`（这是 `axes.unicode_minus` 那个坑的来由）。本机装了字体，不 fire。
  - ★ 于是：**本机跑出来必须恰好是 0 skipped**。多出来的是信号——多 2 条是字体环境变了，
    多几十条是 streamlit 没装，其它任何 skip 都是 bug。
- **`-q` 会叠加**：项目自身的 `addopts = "-q --strict-markers"` 平时无害，但如果你的调用方
  自己也传了 `-q`（CI 包装器、编辑器插件都会），两个 `-q` 叠成 `-qq`，**汇总行会被吃掉**。
  这时加 `-o addopts=""`。裸跑不需要这个参数。
- `filterwarnings = ["error::FutureWarning:quant.*"]` 是活的：`quant` 自己发出的 FutureWarning 直接判失败。
- 测试数据分两档：**手工算的极小数据集**（`MemorySource` + `tests/conftest.py` 的 `tiny_source` /
  `calendar` fixtures）用于单元测试——断言的是能手算出来的期望值；**合成源**（`SyntheticSource`）
  用于集成测试。
- **缺陷注入是常规做法**：关键测试写完要故意把实现改坏，确认测试真的转红，再逐字节还原。
  改动核心判据（缓存命中、前视守卫、撮合规则）时照做。
- `tests/reference/naive_momentum.py` 是一份**独立写法**的动量参照实现，用来交叉验证。

## `quant/` 架构

| 包 | 是什么 |
|---|---|
| `exceptions.py` `utils.py` | 异常层级；日期归一与日历网格 |
| `data/` | `base`（`DataSource` 抽象）、`calendar`、`instrument`、`portal`（前视守卫）、`synthetic`、`cache` |
| `data/sources/` | `csv_source`、`memory`、`qstock_source`（惰性 import）、`web_source`（零依赖 stdlib HTTP：腾讯为主、新浪兜底，含按名字搜代码） |
| `backtest/` | `order` `sizer` `broker` `engine` `recorder` |
| `portfolio/` | `cost`（费用模型）`position`（T+1）`portfolio` |
| `strategy/` | `base` `registry` + `buy_and_hold` `momentum` `diversification` `equal_weight` |
| `analytics/` | `returns` `metrics` `benchmark` `trades` `summary` |
| `report/` | `style`（中文字体）`figures` `tables` |
| `ui/` | `app`（入口）`schema` `presets` `keys` `runner` `sweep` `browse` `widgets` `views` |
| `compat/` | 旧语义复刻，**只为对照**，不是可用路径 |

### 承重规则（改了会静默出错的）

- **`report/` 永不 import streamlit**，`quant/` 顶层也**不** import matplotlib / streamlit / qstock
  （`import quant` 实测三者都不在 `sys.modules` 里）。所以 `report/` 能在纯脚本里用。
- **带自定义 GridSpec 的图必须 `fig.set_layout_engine("none")`**：`report/style.py` 开了
  `figure.autolayout = True`，而 mpl 3.11.2 实测——只要 GridSpec 带了 `height_ratios` /
  `hspace` 这类 kwargs，`get_subplotspec_list()` 就对该图**每一条轴**返回 `None`，
  tight_layout 整张跳过，并且**每次 draw 都发一条 `UserWarning`**（`st.pyplot` 内部
  就是 `savefig`，所以是每渲染一次一条；实测 `test_ui_app.py` 一次跑出 16 条）。
  已在 `equity_drawdown_figure` 上踩过，细节写在那里的 docstring。
- **`ui/` 分成两半**：`app` / `views` / `widgets` 是 UI（可以 import streamlit），
  其余（`schema` `presets` `keys` `runner` `sweep` `browse`）**必须保持 streamlit 无关**——
  它们才能被单测。`quant/ui/__init__.py` 故意只有文档字符串、**不 import 任何东西**，
  否则一 import 包就把 streamlit 拉进纯逻辑模块的依赖图里。
- **`data/portal.py` 是前视守卫**：策略只能拿到光标**之前**的数据。别绕过它直接摸 `DataSource`。
- **`data/cache.py` 的失效挂在 `as_of` 上**：前复权价在每次除权时会被**追溯改写**整条历史，
  所以判据是 `as_of >= end`（`as_of` = 抓取时认定的最近已收盘交易日，来自日历）
  而**不是**"最后一根 bar 的日期"——长期停牌股的最后一根 bar 天然更早，用它会让缓存永不命中。
- **涨跌停幅度只有一个来源：`Instrument.limit_pct`**。凡是要判涨跌停的地方都用它，
  别用数据源或生成器的配置（曾经因此让图上的标记和拒单表互相矛盾）。
- **不许把猜测写成事实**：`browse` 一律说「数据缺口（成因未知）」（`GAP_LABEL`）。
  判据是"交易日历上有、这份行情里没有"，而成因**至少三种**（真停牌 / 还没上市 /
  通道缺失），从 frame 上分不出来。曾经有过"合成模式说停牌 / 真实模式说缺口"的分支，
  随侧栏那个数据源开关一起删了。
- **`build_source()` 是构造数据源的唯一地方**（`ui/runner.py`）。要换源就改它，别在别处 `new` 一个。
- **观感分两处，别合并**：**配色**在仓库根 `.streamlit/config.toml` 的 `[theme]`，**骨架**
  （间距 / 指标卡 / 小节标题）在 `app.py` 的 `_CSS`。理由是作用范围不同——配置
  只在工作目录是仓库根时生效，而注入的 CSS 从哪启动都在。改样式**只用 `data-testid`
  选择器**：`st-emotion-cache-xxxx` 那种哈希类名每次发版都变，写它的样式会在某次升级后
  静默失效（页面看着只是"没那么紧凑了"）。

### UI 约定（碰 `ui/` 时）

- **每个控件都要显式 `key`**（`ui/keys.py` 的 `global_key` / `real_search_hit_key`）：
  `AppTest` 按下标取控件（`at.number_input[3]`）会随渲染分支漂移，只有带 `key` 才能稳定定位。
- **要在渲染后写控件值，必须走 `keys.PENDING_LOAD` + `st.rerun()`**：控件已实例化时直接写
  `st.session_state` 会抛 `StreamlitWidgetAlreadyInstantiatedError`。`app._apply_pending_load()`
  在 `main()` 最开头把它倒进真正的控件键。「载入某一格参数」和「点候选代码追加进代码框」共用这一套。
- **代码框接受名字，所以侧栏现在会联网**：`贵州茅台` → `600519` 的翻译走
  `data/names.py`（**先查本地表、查不到才 suggest**，结果按框里的原文缓存在 `keys.NAME_HITS`
  ——不缓存就是"每按一下别的控件搜一次网"）。于是 **UI 测试里禁止真的发出去**：
  `offline_real` 把 `web_source.search_instruments` 换成了明确的失败，要测名字就注入一张表
  （`monkeypatch.setattr(names, "_TABLE", names.NameTable(...))`）。
- 校验信息在侧栏走 `st.warning`（`_render_errors`），`st.error` 留给"跑挂了"那种更硬的失败。
  **测试要断言 warning，不是 error**。
- 权重类控件的 `key` 必须含策略名：切策略时 Streamlit 会复用 `session_state` 的旧值，
  于是"用户还没动手就看见一片红"。
- `ui/presets.py` 里 `MODE_SINGLE / MODE_SWEEP / MODE_BROWSE` 的**值就是界面上的中文**，
  它们同时被写进 `session_state`，改文案等于改缓存键。

## 领域知识在哪

**在文档字符串里**，不在本文件里。写代码前先读你要改的那个模块的顶部 docstring——
它是这个项目的主要知识载体。三个例子，说明它记的是哪一类东西：

1. `data/sources/web_source.py`：腾讯日线行的列序是 `[date, open, close, high, low, volume]`，
   **不是 OHLC**。按 OHLC 读会把开收、高低全部对调，而**任何一边都不会报错**——
   画出来还是一根像模像样的蜡烛。夹具用的是两个通道的真实返回值，并断言"按 OHLC 读会不一样"。
2. `data/sources/qstock_source.py`：`import qstock` **自己就联网**（模块级 `latest_trade_date()` 打东财），
   所以"没装 qstock"和"东财不通"是**同一个症状**。它的 import 因此放在函数体内。
3. `.gitignore`：为什么必须是 `/data/` 而不是 `data/`——后者是任意层级匹配，会把 `quant/data/`
   一起吃掉，9 个模块静默不进仓库而本地毫无提示。

## 本机环境约束

- **GitHub 的 `git` 通道是通的，`curl` 到 `github.com` 不通**——这两件事不一致，别拿其中一个
  推断另一个（实测：`git ls-remote origin refs/heads/main` 正常返回，而 `curl https://github.com`
  15 秒超时零字节）。
- ★ **`git push` 会报 `Recv failure: Connection was reset` 而远端其实已经更新成功**。
  实测过一次：本地看到 fatal、认定失败，但 `refs/remotes/origin/main` 的 reflog 记的是
  `update by push`，远端确实有了那个提交——丢的是事后读 status 的连接，不是推送本身。
  **判断推没推上去，只能查远端**：

  ```bash
  git ls-remote origin refs/heads/main    # 与本地 git rev-parse main 比对
  ```

  不要凭 push 的输出下结论，也不要因此去改 git 配置或加代理。
- **东财行情域名 0.1 秒被 RST**（这条是真的）：所以 `qstock` 在这台机器上装得上但**取不到数**。
  真实行情只能走腾讯 / 新浪（`HttpQuoteSource`）。
- 仓库根 `data/` 是行情缓存（`data/cache/bars`），被 `.gitignore` 的 `/data/` 挡住，不进版本控制。

## 不要做的事

- 不要用 `pytest.mark.skip` 处理联网依赖——用收集时门控（见「测试约定」）。
- 不要在 `app` / `views` / `widgets` 之外 import streamlit；不要让 `ui/__init__.py` 有 import。
- 不要把业务逻辑写进 `app.py`：它是接线层，判断属于 `schema` / `runner` / `sweep` / `browse`。
- 不要在 `report/` 里 import streamlit。
- 不要顺手"重构"或"清理"没让你碰的东西；一个改动只做一件事。
