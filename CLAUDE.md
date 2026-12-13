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

# 跑测试（全套约 3.5 分钟，1172 条）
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
| `data/sources/` | `csv_source`、`memory`、`qstock_source`（惰性 import）、`web_source`（零依赖 stdlib HTTP：腾讯为主、腾讯美股次之、新浪兜底，含按名字搜代码） |
| `backtest/` | `order` `sizer` `broker` `engine` `recorder` |
| `portfolio/` | `cost`（费用模型）`position`（T+1）`portfolio` |
| `strategy/` | `base` `registry` + `buy_and_hold` `momentum` `diversification` `equal_weight` |
| `analytics/` | `returns` `metrics` `benchmark` `trades` `summary` |
| `report/` | `style`（中文字体）`figures` `tables` |
| `ui/` | `app`（入口）`schema` `presets` `keys` `runner` `sweep` `browse` `market` `widgets` `views` |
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
  ★ 有一类颜色**不在这两处**，是对的：**语义色**——涨跌色、均线色与布林线色
  （`report.figures.UP_COLOR` / `DOWN_COLOR` / `MA_COLORS` / `BOLL_COLORS`）。它们由**画图那一层
  和读数的标记一起**从 `figures` 引，**内联**在 HTML 里，不进 `_CSS`。理由：
  同一个涨色在 plotly 的蜡烛和上面那行数字上必须是同一个，抄进样式表就是第二个
  要同步的地方（"同一个 MA5 在两页是两个颜色"那条的同一类坑）。

### UI 约定（碰 `ui/` 时）

- ★ **侧栏只有一级导航，配置区在主区**（2026-09-19 用户点名改的版面）。四个按钮
  （行情 / 交易 / 工具 / 量化）竖排一列，点它换高亮 + 换主区。`行情` / `量化` 已经
  接上，**交易 / 工具**仍是占位。
  ★ 上一版把摘下来的面板**原样挂回了侧栏**，用户当场否了：「你这还是把之前的搬过来了，
  忘记之前的，重新设计UI啊，右边给你那么多位置，不够你用？」——所以这一格不是
  "把旧东西接回去"，是重排。**别再往侧栏里加控件**：
  `TestStartup::test_the_panel_is_there_only_in_the_quant_section` 两头都钉着
  （面板的 key 必须在 `at.main` 里、侧栏里除导航按钮外一个 key 都不许有）。
- **量化格的版面**（`app._quant_page` + `widgets.render_config_panel`）：
  抬头 → 模式标签栏 → 四张白卡（标的 / 策略与参数 / 区间·资金 / 基准）→ 校验 →
  右对齐的运行按钮 → 结果区。卡的铺法照行情页的"两行同宽"（`widgets._cards_row`：
  上一行不带边框只放 `#### 标题`，下一行 `border=True` 放控件）。扫描模式下多一张
  整宽的「扫描设置」卡，按钮变成「▶ 开始扫描」。
  ★ **面板随分区卸载**：切到别的分区时控件不再渲染，`session_state` 里的控件键被
  Streamlit 清掉——切回来面板回默认值，而结果与指纹还在，于是顶上挂着「配置改过了」。
  认下来了。
  ★ **`MODE_BROWSE` 那几个分支在量化格够不着**（「浏览哪一只」卡、
  `_backtest_container` 的折叠、跳过参数校验、藏运行按钮）：**故意的，别删**——
  行情接手浏览时把 `MODE_BROWSE` 传进同一个面板就活过来了。
  ★ 同一个面板还带着三行按分工属于「工具」的东西（`_render_names_table` /
  `_render_real_search` / `_render_real_cache`）：代码框的名字→代码翻译要靠本地名称表，
  摘走「刷新名称表」那条路就退化成每次查网。工具那一格建起来时整段搬过去。
- ★ **主区里所有 radio 都是"标签栏"，所以成本和成交是下拉**。`app._CSS` 那几条
  `[data-testid="stMain"] [data-testid="stRadioOption"]`（整格等分、圆点藏掉、选中的
  蓝字 + 蓝下划线）**没有作用域限制**，行情页那四排周期用它是对的（四条各占 1/4），
  照搬到量化格就是两条半屏宽的大块。所以：
  * **成本模型 / 成交模式用 `st.selectbox`，不许改回 `st.radio`**。它们各有三条，
    改成 radio 就是两根占满整行的标签条——**看着像坏了，但不报错**。
    `TestStartup::test_the_costs_and_fills_are_dropdowns_not_radios` 是唯一警报
    （它按 key 数主区里的 radio，只许有模式栏和行情页那四排周期）。
    换成下拉也顺手省掉了原来那个「高级」折叠。
  * **换成下拉的代价认下来了**：卡片只有半屏宽，`presets.COST_PRESETS`
    那几条说明六十来个字，**收起来的下拉和展开的候选列表一样宽、一样截**
    （实测 1440 / 1680 下都截到「过户费 0.1bp」为止）。所以两个下拉都带
    `help=`，全文在那个 ⓘ 的悬浮提示里——`help` 要的是**当前那一项**的全文，
    由 `widgets._current_choice` 算（`selectbox` 的返回值那一刻还没拿到）。
    ★ **不许为了排版去缩短 `presets.COST_PRESETS` / `FILL_MODES` 的文案**：
    那是界面上唯一讲清"真实成本扣了哪几项"的地方，缩短等于删掉口径说明。
    `TestStartup::test_the_cost_and_fill_dropdowns_carry_their_full_text` 钉着
    "全文在 help 里"和"help 跟着选择走"（换到 `zero` 还显示"真实成本"那段的话，
    用户读到的是另一个口径的说明）。
  * **模式栏那两条要单独收窄**：`widgets._render_mode_bar` 把它们套在
    `st.container(key=keys.MODE_BAR)` 里，`app._CSS` 用生成的
    `st-key-q_mode_bar` 类名给 `flex: 0 0 auto` + 左右内边距（只覆盖宽度，颜色 /
    下划线 / 圆点沿用上面那组）。**`keys.MODE_BAR` 是接口**：改了而不同步改 CSS，
    页面只是"两个大块又回来了"——`TestStartup::test_the_mode_bar_carries_its_own_css_hook`
    把两段字符串钉在一处。这跟 `keys.overlay_row_key` 是同一个套路。
  * 主区里再加 radio 之前先想清楚它会不会变成一整行标签；真要加就得给它一个自己的
    容器钩子。
- **行情页（`ui/market.py` + `app._market_page`）的四条约定**：
  ①**四个区域是四次独立取数**，一格失败只写一句话，不带走另外三格——所以
  `market.build` **不抛**（和 `browse.build_browse` 故意相反），但只接
  `QuantError` / `ValueError`，框架 bug 照旧往外抛。
  ②**口径逐只挑**（`presets.MARKET_FQTS = (1, 0)`，2026-09-18 起）：`market._fetch`
  依次试前复权 → 不复权，**第一份非空的算数**，用哪一档记在 `PanelView.fqt` 里。
  ★ **本地算不出前复权**：前复权 = 原始价 × 复权因子，因子来自除权除息那张表，
  而我们手上没有（`web_source` 三个 Transport 只解析 OHLCV，腾讯的 `qfqday` 是它
  替我们算好的），从跳空反推就是猜。所以只能问通道要——实测（后缀空 / `qfq` /
  `hfq` 各一次）：`sh510300` / `sz159915` 三档都有；`sh513520` 和**指数**三个后缀
  回的是**同一份 `day`**。★ 指数那一行不是损失（指数没有除权除息，两档逐位相同），
  真正退档的只有 `sh513520` 这一类。
  ★ 代价：退档那次请求**必然失败、不进缓存**，所以每次重跑都要再来一次（实测
  热缓存下 `sh000001` 0.28 s、`sh513520` 0.21 s；美股那一格不发请求——那条通道
  `supports()` 只认 `fqt=0`，0.06 s 是读缓存）。认下来了——换来"不必在本地维护
  一张哪只标的没有复权序列的名单"。
  ★ 口径**只在页头那一句**（`views.MARKET_CALIBER`）里讲：退档那一格的跳空是
  分红 / 送股，不是行情。★ 它**不逐格印**——2026-09-18 用户看着页面点名不要那行字
  （"不需要添加"），别"顺手"加回每一格下面。`PanelView.fqt` 仍然记着"这一帧用的
  是哪一档"，只是页面上不印。回测那条路不受影响（`runner.build_source` 钉死 `fqt=1`）。
  ③下拉的 `key` 含**区域名**（`keys.market_key`），不含下标：区域可增删，下标一挪位，
  `session_state` 里的选择会**静默跑到别的那一格头上**。
  ④`presets.MARKET_PANELS` 的每个代码都要过 `is_quote_code`；指数的代码**必须
  显式带 `sh`/`sz` 前缀**（`000001` 的歧义），美股**必须带 `us` 前缀**（走的是
  `TencentUsTransport` 那条另一个接口）。这三条都有测试钉着。
- **美股指数不是腾讯那条接口**：`fqkline/get` 对美股**只回当天一根**（是个成功的
  返回值，回退链会就此停下），得走 `usfqkline/get`——而那条**认根数不认日期**、
  根数超 640 **直接返空**。差异全写在 `TencentUsTransport` 的 docstring 里。
- **行情页那四张 K 线是 plotly 画的**（`views._market_chart`），不是
  `report.figures.kline_figure`：那一页要**缩放和拖动**，静态 PNG 做不到。
  六件事必须一起有，少一件就是"看着像有、其实没有"：
  ①`scrollZoom`（plotly **默认关**，不显式打开就只能滚页面）；
  ②`dragmode="pan"`（出厂是框选**缩放**，用户说的"移动"是按住拖走）；
  ③K 线下面那一格是**成交量**（`make_subplots` 两块共用横轴），**不是**
  rangeslider——用户明确不要那条能拖的滑块（"已经能拖动了，滑框删掉"）。
  ★ 它**必须显式写 `rangeslider.visible = False`**（两条横轴都写），
  "不写"是**关不掉**的：plotly 前端会给蜡烛图自己配一条——plotly.js 里
  candlestick / ohlc 的 defaults 各有一句
  `layout._requestRangeslider[axId] = true`，而 rangeslider 组件的
  `handleDefaults` 判据是"输入里有 rangeslider **或者**被请求过"。
  ★ 这个坑的**假修复**长这样：
  `assert not layout["xaxis"].get("rangeslider", {}).get("visible", False)`
  ——我们一个字都没写时它**通过**。测试要钉的是那个显式的 `False`。柱子按当根方向着色（收 ≥ 开
  用涨色），和蜡烛同一个判据；成交量只有大小没有方向，一排灰柱子读不出
  "放量上涨还是放量下跌"。成交量那格的 y 要 `fixedrange`，否则滚轮缩放
  会把两条轴一起拉，柱子被拉成一条直线；
  ④**默认视野（约 60 根）的 `range` 必须写在 `xaxis2` 上**：
  `shared_xaxes=True` 把 `matches: "x2"` 挂在**上面**那条（上面跟随下面），
  写在上面会被覆盖——**覆盖不报错**，只是一打开就是一年。上面那条也写了
  一份（同一个变量），防那个方向在别的版本里反过来；
  ④′**横轴是等距的 `type="category"`**，不是日期轴——用户点名要券商 app
  那个观感：蜡烛**肩并肩**。日期轴上"周五→周一"中间是**空的**（实测上证
  指数一年里有 45 处 3 天空档，外加春节 9 天），整张图看着断断续续。
  三条一起才有这个效果，少一条就是"看着改好了其实没改"：
  * **x 传 `%Y-%m-%d` 字符串**（`frame.index.strftime`），不是 `DatetimeIndex`
    ——分类轴的刻度标签就是**类别名本身**，传时间戳会印出
    `2026-09-16T00:00:00.000000000`；
  * **五条 trace 共用同一个 x**：类别表是按"出现的先后"收集的，其中一条
    换写法就编出两份表，两条线**错位**画而不报错（有测试逐条比对 x）；
  * **`range` 换成序号**（`market.view_indices`）：分类轴的 range 用
    "每个类别从 0 开始按出现先后编号"的那个号，交日期进去不报错、夹出别的
    区间。`searchsorted` 顺手把"起点夹在第一根上"也接住了。
  ★ 代价要认下来：分类轴上**时间不再等距**——停牌三个月和停牌一天是同一个
  宽度。这一页问的是"它长什么样"，跨度由周期表达；**判缺口是浏览页的事**
  （那边是位置轴，缺口看得见）；
  ⑤**红涨绿跌要两根都给**——`increasing`/`decreasing` 各有 `line.color`
  （影线）和 `fillcolor`（实体），只给一半的话另一半还是 plotly 出厂的
  **绿涨红跌**，图看着很正常但每根蜡烛都在说反话。色号引
  `report.figures.UP_COLOR` / `DOWN_COLOR`（为此把它们从 `_UP_COLOR` 改成公开名），
  不在这里重写一份。
  ★ **跌色 2026-09-17 换过一代**：`#2e8b57`（海绿）→ `#0d8a80`（青绿），色相取自
  东方财富 App（实测 `#58e0d8`），**但那个原色不能直接用**——它在**白底**上的
  对比度只有 **1.61**，东财那一页是深色底（实测 `#080808`）。做法是保色相、
  压暗到原来的对比度（4.25 → 4.23）。★ 涨色没动：东财实测 `#b04040` 和现有的
  `#c0504d` 是同一族砖红。★ `tests/test_report_figures.py` 有一条**白底对比度
  ≥ 4.0** 的下限钉着这两个色号，防止下次"照着那个 app 再调一下"时把亮青绿搬过来
  ——那种改动不报错、也不难看，只是看不清。
  ★ K 线那格的 y **不设固定区间**（`autorange`）：初始视野是三个月而数据是
  一年，把 y 钉在三个月的高低点上，缩回一年时上面那段就被**裁掉**——图上
  少一截而不报错。代价是初次渲染时三个月那段看着扁一点，一缩放 y 就重算了；
  ⑥**`hovermode=False`——不要悬停浮层**。原来开的是 `"x unified"`，它把当天
  的开高低收 + 成交量列成一块浮层，而浮层贴在**被悬停那一格的顶部**：鼠标扫到
  成交量上时，它正好压在成交量上面（用户的原话是"成交量上面的区间统计"）。
  ★ 别把 `False` 写成"缺省就行"——plotly 的缺省是 `"closest"`，照样弹框，
  只是小一点、跟着光标跑。
  ⑦**两条均线各在自己那格里**：价均线（`market.moving_averages`）**紧跟在
  蜡烛后面**加、排在成交量前面；量均线（`market.volume_moving_averages`）
  排在**成交量柱子之后**。两处都是 **z 序**的理由：同一格里后面的 trace 画在
  上面——价均线排到成交量之后就是画到成交量那格上去了，量均线排到柱子之前
  就是整条被柱子盖住（数据全对，图上什么都看不见）。
  ★ 这条的**理由换过**：原来写的是"plotly 的图例顺序就是 trace 顺序"，图例
  2026-09-18 删了（见 ⑧），现在只剩 z 序和 `tests/test_ui_app.py` 里那条按
  `traces[1:1 + len(MA_WINDOWS)]` 取价均线的假设——★ **别再写 `traces[1:-1]`**，
  量均线加进来之后它指的是别的东西，而测试看着还是通过的。
  ★ **2026-09-18 那一格改成「均线 / 布林线」二选一**（用户点名，照东财 K 线页
  那个「均线 ▾」下拉；控件本身就是 `st.selectbox`，见下面「周期」那条）：
  位置还是"蜡烛后面、成交量前面"这一句，只是那 1~5 条
  trace 由 `views._overlay_traces(view)` 按 `view.overlay` 挑——均线五条
  （`market.moving_averages`，`MA_COLORS[w]`）**或**布林线三条
  （`market.bollinger_bands`，`BOLL_COLORS[键]`）。★ 布林线**不是**第六、七、
  八条：那是十一条线挤一格，而图上只表现为"看着有点乱"。
  ★ 于是 `traces[1:1 + len(MA_WINDOWS)]` 那句**只在均线那一档成立**——测试要么
  按名字取（`MA5` / `BOLL-upper` / `量MA5` 都在 `name` 里，见 `_overlay_traces`
  的 ★），要么先确认那一档选的是均线。别按固定下标写死。
  ★ **量均线的窗口是另一张表**（`market.VOLUME_MA_WINDOWS`，5/10/20），
  不是 `MA_WINDOWS[:3]`：写成切片的话，改价均线时量均线会跟着**默默地**变。
  ★ 上限必须 `<= max(MA_WINDOWS)`：`lookback_years` 的预热是按**最长那根
  均线**定的（月线那一档 11 年 = 132 根，刚够 63 + 60），量均线更长的话
  月线当场不够，而图上只表现为"量均线开头空一截"。有测试钉着这个大小关系。
  ★ **布林线那个 `market.BOLL_WINDOW` 受同一条约束**（也是 20，凑巧不用改
  `lookback_years`）——但它是**凑巧**：布林线要的预热量和 MA20 **恰好**一样，
  `tests/test_ui_market.py` 有一条把 `BOLL_WINDOW <= max(MA_WINDOWS)` 钉住。
  ★ 三样都和**浏览页共用同一份**：窗口 `browse.MA_WINDOWS`（= `market.MA_WINDOWS`）、
  算法 `close.rolling(w).mean()`、配色 `report.figures.MA_COLORS`。各写一份的话，
  同一个 MA5 在两页是两个颜色，用户来回看会以为有一张画错了（和 `UP_COLOR`
  那条同一个理由）。★ 行情页是 `MA_COLORS[w]` **直接下标**，浏览页那边找不到
  颜色会退到灰——**加窗口时必须同时补颜色**，否则这里当场 `KeyError`。
  ★ 窗口数的是**根数、不随周期换算**：年线上的 MA5 是"5 根年线" = 5 年。
  这是主流券商 app 的做法，也是 `MA_WINDOWS` 那张表本来的意思。
  ★ **2026-09-18 从三条（5/10/20）加到五条（5/10/20/30/60）**，照东财那一页。
  加窗口**不是白拿的**，两处代价都认下来了：①配色表要同时补两条，而且东财那
  五条**一个都不能搬**——它的 MA5 / MA60 是纯白（白底 **1.00**）、MA10 亮黄
  `#ffd700`（1.40）、MA30 亮绿 `#00c000`（2.46）、MA20 洋红 `#ff00ff`（3.14），
  全是给深色底调的；做法和跌色那次同一条（**保色相、压到白底看得见**），
  `tests/test_report_figures.py` 现在对**五条一起**钉 ≥ 4.0。★ 那次顺手查出
  **已经在线上**的毛病：MA10 那支橙 `#e08214` 只有 **2.85**，连 WCAG 对"图形"
  的下限 3.0 都够不着——压暗成 `#b86808`（色相 32.4° → 32.7°，对比度 4.18）。
  ②**预热变长了**：`lookback_years` 是按"默认视野 + 最长均线的预热"定的，
  最长窗口 20 → 60 之后**月线那一档当场不够**（10 年月线 120 根 < 63 + 60），
  所以月线从 10 年改成 **11 年**。这条不是拍脑袋，是
  `tests/test_ui_market.py` 里那条把"取多少"和"看多少"绑在一起的断言算出来的。
  ⑧**图上方只有一行读数**（`views.render_market_readout`，类 `.q-lines`）。
  ★ 2026-09-18 当天它又搬过一次家：**从"图上面整一行"挪到框里第三行的右半边**
  ——左边是「均线 ▾」，读数跟在它后面（东财那一页就是「均线 ▾」后头跟着数值）。
  位置由 `widgets.market_overlay_row` 摆，那个函数**把右格交出来**（返回
  `DeltaGenerator`），`app._market_page` 在 `market.build` 之后 `with` 进去画：
  读数的内容要 `PanelView`，而 `view` 要等取数完才有——所以是"先摆位、后填"，
  ★ 别再把它挪回 `render_market_panel` 里：那样"换叠线"和"读数跟着换"就隔了
  一行，而且**取不到数的那一格会把整页带走**（`view.frame` 是 `None`，
  当时就是 `if view.ok` 那个判断留在了原地——`TypeError` 不是 `QuantError`，
  `market.build` 那层兜不住）。现在 `render_market_readout` 自己先看 `view.ok`。
  ★ 2026-09-18 加布林线时从 `render_market_ma` 改名、
  类名从 `.q-ma` 改成 `.q-lines`：这一行现在装的不只是均线——选了布林线，里面
  就是「上轨 12.34↑ / 中轨 12.01↑ / 下轨 11.68↑」三格（同 `LinePoint` 由
  `MaPoint` 改名那件事）。★ **图和读数必须看同一个 `view.overlay`**
  （`market.overlay_readout` / `views._overlay_traces`）：只改一半——图换了、
  读数没换——读数里那串数字和图上的线**对不上**，而两边各自看着都正常。
  两套颜色表的键是**同名**的（均线是窗口号、布林线是 `upper/mid/lower`），
  所以 `colors[point.key]` 一张表达式管两边。
  ★ **2026-09-18 用户让删了三样**，三样都是**故意**删的，别"修"回来：
  **①报价行**（最新价 / 涨跌幅 / 开 高 低，原 `views.render_market_quote`）
  ——`market.Quote` / `last_quote` / `_price` 那一套**留着、仍有单测**（见 `Quote`
  的 ★ 记号），删的只是页面上那一行；`_CSS` 里 `.q-quote` 也跟着删了。
  **③成交量均线那一行读数**（原 `render_market_volume_ma`，类 `.q-vma`）——
  同一天用户看着页面点名的，删的同样只是**页面上那一行**：
  `market.volume_ma_readout` / `_volume` 那套**留着、仍有单测**
  （`tests/test_ui_market.py::TestTheVolumeMa`），`_CSS` 里 `.q-vma` 与
  `.q-vma-label` 跟着删。★ **图上那三条量均线照旧**，见 ⑦ 的最后那条
  ——它们是"就删了一行字"这件事上最容易连坐的东西。
  **②图右边那列图例**（`—— MA5` / `—— MA10` …）——plotly 默认贴在图的右边，
  从半屏宽的一格里竖着抠走一条。★ 于是"哪条线是哪条"**只剩两处**：价格那五条
  靠**这一行读数**，成交量那三条靠**和价格同窗口那条同色**（它的读数行也被删了，
  见 ③）。★ 关图例是**两条锁**：
  每条 trace 的 `showlegend=False`（新 trace 默认 `True`，会把它整个带回来）
  **和** `layout.showlegend=False`（总开关，trace 越不过），
  `tests/test_ui_app.py` 两条都钉着——和 rangeslider 那条同一个道理，
  少一条就是"看着改好了其实没改"。
  ★ 报价行**本来也只有四个数**——换手率、成交额、涨跌家数、涨跌停、净流入
  **一个都拿不到**（`web_source` 的三个 Transport 只解析 OHLCV，`qstock` 那条路
  本机取不到数、本来也丢掉了换手率），摆一个填不上的字段比不摆更糟。
  ★ **口径跟着周期走**：喂进去的是**合并后**的 frame，所以周线上的「开 / 高 /
  低」是**本周**的、涨跌幅是**本周 vs 上周**——页面上**一个字都不提"今日"**，
  那句话在日线上对、在周线上是假的而两种写法长得一样。★ 数字**只在一处格式化**
  （`market._price`：`>= 10` 两位、`< 10` 三位——ETF 挂在 1.2 元，两位会把
  0.3% 的波动四舍五入掉）。★ 颜色**内联**（`MA_COLORS`；报价行那阵子还带
  `UP_COLOR` / `DOWN_COLOR`），不进 `_CSS`：那是语义色，同一份 token 已经在
  画图那层用了，抄进样式表就是第二个要同步的地方。★ 均线读数用
  `MA_COLORS[w]` **直接下标**（同 ⑤ 的理由），窗口比行情长时写「—」不写 0。
  ★ **量均线那三条也引 `MA_COLORS`**，和价格那几条**同窗口的线同一个颜色**——
  这是**故意的**，东财不是这样（那一页价、量各一套色号），而且东财那几支本来就是
  给深色底调的、搬不过来。★ 现在这一条**更重了**：图例删了、量那一行的读数也
  删了，**同色是那三条线唯一的身份**——改成两套色号，它们就成了三条没有名字的线。
  ★ 每条线后面跟一个 **`↑` / `↓`**（`market.LinePoint.arrow`，方向 = **最后两根**
  谁高），东财那一页就是这样，箭头**和数值同一个颜色**。**走平不给箭头、也不给
  `→`**：`→` 是一句"它在走平"的读数，而均线天天在动，真走平的那天只是四舍五入
  看不出来。**只有一根**时方向是 `None` 不是 `0`——`0` 会印成一个"走平"的读数，
  而那天根本没有上一根可以比（同 `Quote.change` 那条）。★ `NaN` 的线（窗口
  比行情长）**既没有值也没有方向**：随手写 `last > previous` 的话 NaN 比较恒为
  `False`，会**静默**在「—」后面跟一个 `↓`。★ 五格在窄框里**自动折成两行**
  （`.q-lines` 的 `flex-wrap`）：行是浏览器按宽度折的，不是写死的。★ 布林线那
  三格同理（3 格比 5 格短，一般折不了）。
  ★ **布林线的口径是「选的」不是「实测的」**（`market.bollinger_bands` 的 ★）：
  参数 BOLL(20,2)、标准差取 pandas 缺省的**样本**标准差（`ddof=1`）。本机到不了
  东财（域名被 RST），没法和它的数字对一遍——所以别在任何地方写成"和东财一致"。
  中轨**就是** MA20（同一个 `rolling(20).mean()`，有测试逐值钉着），
  `BOLL_COLORS["mid"]` 因此**故意等于** `MA_COLORS[20]`：两套是二选一的，用户
  来回切的时候"中间那条线"的颜色不该跳。上下轨**共用一支靛蓝**（`#283593`）：
  一个布林带是**一个**东西，位置自己说明谁是上谁是下，不必花两个色号。
  ★ 那支靛蓝是**我们自己挑的，不是从东财搬的**（它那一页也是深色底 `#080808`，
  和跌色、均线那五条同一条路），`tests/test_report_figures.py` 的白底 ≥ 4.0
  对它同样生效。
  ⑨**价格刻度画在图里**（`yaxis` / `yaxis2` 都 `ticklabelposition="inside"`），
  底下的日期标签**只要 4 个**（`xaxis2.nticks = 4`）。两者都是东财那一页的样子。
  ★ `margin.l` 要**跟着从 46 降到 8**：只搬刻度不搬边距，左边会白留一条，
  不报错、只是四格并排时白白窄一截（有测试钉着）。★ `nticks` 是**按当前视野**
  挑的（缩放之后重挑），所以别换成写死的 `tickvals`——那个跟着数据走、不跟着
  视野走。★ 日期的写法是 **`20260917`、不带分隔符**（`views._MARKET_DATE_FORMAT`）：
  分类轴的刻度标签就是类别名本身，所以这个格式**直接决定底下印什么**。四个日期
  并排在半屏宽的一格里，`2026-09-17` 那两条横占的地方是从 K 线上抠出来的。
  ★ 这个格式**只在这一处用**，页面别处（图下面的 `short_note`、浏览页的区间）
  仍写 `2026-09-17`，那里是整句话。★ 日期**唯一**是隐含前提：重复的话分类轴会
  把两根蜡烛合并成一个类别；四档取的都是"那一格最后一根真实行情那天"，天然唯一。
  ★ 不画最高/最低箭头标注：annotation 钉在**数据坐标**上，视野一缩
  就跑到屏幕外，比不标更糟。
  ⑩**图高跟着窗口高矮走**（2026-09-18 起，用户问"是不是没有自适应屏幕分辨率"）：
  `st.plotly_chart(..., height="stretch")` + `app._CSS` 里
  `[data-testid="stPlotlyChart"] { height: clamp(340px, 50vh - 22rem, 720px) }`。
  ★ **两头都不能省**，少一头就是"看着自适应了其实没有"：图里**不许有**
  `height`（`layout.height` 是像素，服务端不知道窗口多高——写上去大屏上永远
  那么矮），样式表那条必须**含 `50vh`**（写成 `height: 340px !important`
  一样是全绿）。`tests/test_ui_app.py::test_the_chart_height_follows_the_window`
  两条都钉着，而且把 CSS 的地板和 `views._MARKET_CHART_HEIGHT` **对成同一个数**
  （那个常量现在**只剩"地板"这一个身份**）。
  ★ 中段那个 `22rem` 是**照实测倒推**的，不是拍的：整页 = 实测 **645px 固定开销**
  + 2×图高（2×2 两排），所以一格最多 `50vh − 20.2rem`。实测（视口高 900 / 1080 /
  1200 / 1440 / 1600 / 1920 / 2160 → 图高）340/340/340/368/448/608/720，
  最后一格底边 1325/1325/1325/1381/1541/1781/2085——**"装得下就一定装得下"**，
  地板那一档（视口高 < 约 1384px）与改之前**逐像素相同**。
  ★ 量"装不装得下"**不能用 `stMain` 的 `scrollHeight`**：它被主区自己的高度
  顶着，恒等于视口高（实测 1440 的窗口它也给 1440，看着"正好一屏"）。
  要量**最后一格列元素的底边**。
  ★ `!important` 这一版**不是必须的**（实测那三层的 `style` 都是空的），留着是
  防 `height="stretch"` 将来被实现成行内高度——那种退化**不报错**。
  ★ **窄窗口不折成一列，是 2026-09-19 问过用户、他选的"不折"**（当时给的三个
  选项：不折 / 窄于 1100px 折 / 窄于 800px 折）。实测视口 800px 时四个框仍然
  并排、**不会自己折**（那时框里那一行是"左格 96px + 读数格 192px"，
  流式布局在 main 宽降到约 500px 之前从不合并列）。要折就得动 `app._market_page` 的"两行同宽"（标题在框外、
  靠两行列数相同对齐），并且放弃"四张同屏"这个当初专门定下来的设计——
  **别再提**，用户已经权衡过这一条了。
- **行情页「取多少」和「先看多少」是两个值**（`period.lookback_years`、
  `period.view_months`，`market.view_window` 算后者）。别合并成一个：只取
  默认视野那一段的话，图上"缩小"就没有东西可缩。★ 两样都按 **`DateOffset`**
  算（月 / 年），不是固定天数——"3 个月"不是 90 天（5 月 31 日往回是 2 月 29 日），
  "2 年"也不是 730 天（跨闰年时 `DateOffset` **多给一天**，方向是安全的）。
  ★ 视野起点还要**夹在数据第一根上**，不然刚上市的标的图左边会空一块。
  ★ `view_window` 给的是**日期**，而画图那一层要的是**分类轴上的序号**
  ——中间隔着 `market.view_indices`（`searchsorted`），别把日期直接塞进
  `range`（见下面那条 ④′）。
- **行情页的「周期」在每格自己的框里面**（`presets.MARKET_PERIODS` +
  `keys.period_key(区域名)` + `widgets.market_period(panel)`）——用户点名要的
  位置：周期是**这张图**的属性，摆在页头会让人以为它只作用于某一张图。
  ★ 它是 `st.radio(horizontal=True)`，不是下拉：四个选项都短，横排就是券商
  app 里那排「日K / 周K / 月K / 年K」。标签**收起来**（框里上下都是控件，
  摊开就是多占一行），但不能删——删了读屏软件念不出来。
  ★ key **含区域名**（`keys.period_key`），和 `market_key` 同一条规矩：四格是
  同轮渲染的四个控件，共用一个 key 直接白屏；含下标则会在增删区域时静默挪位。
  ★ **2026-09-18 起每格是"三行控件"，照东财那一页排**（用户当天点名的第二次
  改版："跟东财一样，将日周月年K线重新布局"）：

      日K   周K   月K   年K        ①整行的标签栏（`market_period`）
      [sh000001 · 上证指数     ▾]  ②整行（`market_select`）
      [均线 ▾] MA5 3,880↓ MA10 …   ③`market_overlay_row`：左叠线、右读数

  ★ ①②由 `widgets.market_controls(panel)` 摆（返回 `(代码, 周期)`，**叠线不在
  里面**）；③由 `widgets.market_overlay_row(panel)` 摆（返回 `(叠线标签, 右格)`）。
  ★ **它上一版是"三个控件挤一行"**（`st.columns((3, 2, 2))`）：周期只有 2/7 宽，
  四个标签**当场折成两行**（实测 `日线 周线` / `月线 年线`）——所以改版不是
  "换个好看的排法"，是它本来就摆不下。整行之后四格等分，谁都不折。
  ★ 代价是**一格多出一行**（两行控件变三行）。这是拿高度换东财那个形状，
  **别拿"高度"当理由改回去**——四格并排时"第二排还在同一屏里"确实变紧了。
  ★ **标签栏那个样子是 `app._CSS` 画的**（几条 `stRadioOption` 规则：整格等分、
  圆点藏掉、选中的蓝字 + 蓝下划线）。控件本身没换——"选中了哪个"始终是
  streamlit 的事（`session_state` / `AppTest` 都认 `radio`），换成自己拼的
  HTML 按钮就等于把这件事从 streamlit 手里拿走。
  ★ 那几条 CSS 有**三个坑**，都写在 `_CSS` 里那段 ★ 上：①圆点是**两层**
  （外面 16×16 带底色的 div + 里面那个空 div），只藏一层的话四个实心圆点还在，
  而它看着挺正常；②`stRadioGroup` 上面两层（`stRadio`/`stElementContainer`）是
  `fit-content`，光给 group 写 `width:100%` 还是挤在左边；③选中态在 DOM 上是
  `data-selected="true"`，不用 `:has()` 也选得到。**改这几条要实机看一眼**
  （`playwright` + 本机 Chrome，见下），照着猜写不报错、只是看着不像东财了。
  ★ 三个控件**形状不同，是故意的**（别"统一"成一种）：标的和叠线是**下拉**，
  周期是横排 `radio` 的"标签栏"。周期要四个选项一眼看全，叠线两个选项、选完
  只需要看见选中的那一个——**照东财那一格的「均线 ▾」**（同一天第二次点名，
  第一次给的是横排 radio）。
  ★ 叠线那个下拉**别想用 `width="content"` 贴字**：本机这版 streamlit 的
  `selectbox` 不收 `content`（只有 `stretch` 或整数像素），传了当场
  `StreamlitInvalidWidthError`、四格全白。
  ★ ③那一行**左格是死像素 96px**（`_OVERLAY_SELECT_WIDTH`，2026-09-18 改的；
  那条比例 `_OVERLAY_ROW_WIDTHS = (1, 3)` 降级成"CSS 没命中时的兜底"）。
  ★ 为什么不能靠比例：它是**按窗口算的**，左边那格有多少像素**跟着浏览器窗口走**。
  2026-09-18 的经过，别重犯：用户说「均线框太大了」→ 从 `1:3` 收到 `1:5`
  → 用户回「框里的字都显示不全了」。当时**只在 1680px 下量过**，那一档
  1:5 = 87px、余量 11px，看着是安全的；而 1440px 下同一个比例只有 **67px**、
  文字区 33px，装不下「布林线」那 42px，**当场截断**（1280px 下更窄）。
  ★ 控件那两个数是实测的：`14px` 下三个汉字 **42px**，控件本身的固定开销
  （内边距 + 箭头）**34px**，所以 **76px** 是下限，取 **96px** 留余量。
  ★ **这个数写了两处，必须一致**：控件的 `width=`（Python）和那条 CSS
  （`flex: 0 0 96px !important`，钉**左格**）。只写控件：窗口一宽，比例给的那格
  （2560 下 260px）比控件宽得多，下拉和读数之间空一大截；只写 CSS：类名一变就
  退回比例截断那条老路。
  ★ 那条 CSS 的钩子是**那行外面的容器**（`keys.overlay_row_key` →
  DOM 上的 `st-key-q_market_overlay_row_<区域名>`，`app._CSS` 用
  `[class*=…]` 找它）。★ **`st.columns` 的 `spec` 只收比例**——`[96, "stretch"]`
  那种写法当场抛 `StreamlitInvalidParameterTypeError: Invalid 'spec' type`，
  所以"左格 96px"这件事只能交给 CSS（`!important` 压掉行内 `flex: 1 1 0%`）。
  `tests/test_ui_app.py::test_the_overlay_row_pins_the_dropdown_to_a_fixed_width`
  把"类名 / 像素数"这两段字符串钉在一起。
  ★ **没动它的高度**（还是 streamlit 控件的 40px）：同框里上面那个标的下拉
  也是 40px，单把这一格压矮会让同一列两个下拉不一样高——真觉得高再说。
  ★ 控件在框里**多套了一层**（③那行外面是那个带 key 的容器、里面才是内层
  `st.columns`），所以 `AppTest` 里"控件在不在框里"必须**递归**读元素树
  ——`tests/test_ui_app.py` 的 `keys_under` 就是干这个的；框的直接子节点里，
  前三行**恰好**是 `Radio` / `Selectbox` / `Block`（那条测试钉的就是这个顺序，
  那层容器的节点类型是 `flex_container`，它自己的 key 按 `controls[2].key` 认）。
  ★ **窗口只能在循环里算**（`app._market_page`）：周期是每格自己的，取多长
  （`lookback_years`）自然也是——提到循环外面就是四格共用一个周期了，而图上
  只表现为"都变长了"，不报错。控件也必须排在 `market.window()` **之前**，
  顺序反了是"换了周期要等下一轮才生效"，现象是"点了没反应"。
  ★ 页面上**没有**「取数区间」这种控件：能看多少根才是用户关心的，"取多少根日线"
  是实现细节（`lookback_years` 按**根数**定：四种周期都要"默认视野约 60 根 +
  **最长那根均线**的预热"，2026-09-18 最长窗口从 20 变 60 之后月线那一档
  跟着从 10 年改成 11 年，理由见 ⑦）。★ 于是后面三档**明知**超过回退链里的新浪（1023 根 ≈ 4 年）
  和腾讯美股（640 根 ≈ 2.5 年）——超出不等于可以不说，够不着的那一截由
  `short_note` 讲明白。
- **周 / 月 / 年线是本地合并日线来的**（`market.resample`），**不是**去调通道的
  周月线接口——那几条端点在这台机器上从没实测过（"不写没验证的代码"），而本地
  合并白送一个年线：没有任何通道提供它。★ 所以 `build` 里的 `get_bars`
  **永远不传 `freq`**：换周期不产生新的缓存条目（缓存是按 freq 分区的，
  在那里传 freq 会把同一个标的的日线和周线落成两份）。四处坑：
  ①**空 bin 必须用 `dropna(subset=["close"])` 丢**，不能 `dropna(how="all")`——
  `sum()` 对"这一段一根 K 线都没有"的 bin 返回 **0.0 而不是 NaN**（pandas 的
  `min_count` 缺省是 0），于是那一行看着"有量"、被留下，图上多出一根开高低收
  全是 NaN、量 0 的**幽灵蜡烛**（春节整周休市就会这样），而它看起来就是一根
  跌到底的蜡烛；
  ②**横轴刻度取"这一格里最后一根真实行情的那天"**（`last_day.reindex`），不用
  pandas 给的 bin 标签：`W-FRI`/`ME`/`YE` 标的是这一段的**末尾**，而当前这一
  周 / 月 / 年还没走完，标签会落在**未来**（今天周三，标签是这周五），图上于是
  出现一根画在"今天右边"的蜡烛；
  ③`rule` 用 `ME`/`YE`，**不是** `M`/`Y`——后者在 pandas 3 里发 `FutureWarning`，
  而这个仓库把它判成失败（什么时候红取决于 pandas 版本，不是取决于这段代码）；
  ④**日线那一档 `rule` 是 `None`，原样返回**，不是"按日重采样一遍"。
  ★ 最后一根**未走完的**周期**故意不剔除**：收盘价就是最新价。剔掉 = 图上
  看不到今天，比"最后一根的量看着小"糟得多。
- **`short_note` 判的是日线，必须赶在合并之前**（`market.build`）。合并之后
  frame 的第一根是"这一段区间的末尾"，拿它和起点比会平白多出几十天——年线上
  会冒出一句"图上的第一根比区间起点晚了三百多天"，而前面一根都不缺。那句假话
  给的日期和天数**都算得对**，只有结论不对。有测试钉着（周 / 月 / 年三档都跑）。
- **通道给的比要的短时，页面上必须说一句**（`market.short_note` → `PanelView.note`）。
  通道**不抛异常**（腾讯美股只认根数，给多少算多少），所以图上会静静地短一截
  ——"少一段不报错"正是这一页最不能接受的那种失败。★ 判据只用**取回来的 frame**
  的第一根，**不用** `source.notes`：那条 note 只在真的联网那次才有，落盘缓存
  命中时读到的是**上一格**留下的旧话，写错格子比不写更糟。★ 措辞**不说成因**
  （通道只能给这么久 / 上市晚 / 那段真没有，从 frame 上分不出来），和浏览页那条
  「数据缺口（成因未知）」同一条规矩；留了 15 天余量给长假，免得休市日冒出一句话。
- **行情页的版面是"两行同宽"**：标题在**框外面**，所以 `app._market_page`
  每一排铺**两行**列——上一行 `st.columns(len(row))` 放标题，下一行
  `st.columns(len(row), border=True)` 放框（控件 + 图上方**那行**读数 + 图 + 说明）。
  两行列数必须相同，改一个就得改另一个，否则标题会错到别的框头上（有测试钉着）。
  ★ 测试按"这列里有没有 `#### ` 小节标题"筛，别去数列数：不带边框的列**远不止
  那四个标题列**——每个框里还有一行无边框列（③「叠线 + 读数」，
  `market_overlay_row` 的 `st.columns`），四个框就是八列。
  "无边框 = 标题行"本来就不是这条测试想说的东西。
- **一级导航的三个坑**（都是实测）：①选中态在 `keys.NAV`（状态键），按钮键走
  `keys.nav_key(分区名)`——四个是**同轮渲染的四个控件**，共用一个 key 会白屏。
  ②`type=`（蓝底）是**画的参数**，而"被按下"是渲染**之后**才知道的：写完状态
  **必须 `st.rerun()`**，否则高亮晚一轮（实测：`.click().run()` 之后断言 `primary`
  拿到 `secondary`）；「载入某一格」踩的是同一个坑。③`icon=":material/xxx:"` 写错
  **不报错**，只是空白——所以只挑 Material 标准名。
  ④「一列」这件事在 `AppTest` 里只能这样断言：元素树按**父块**铺开，两列时
  `at.sidebar.button` 的顺序会变成 行情 / 工具 / 交易 / 量化。
- **下面的约定描述的是量化格那套配置面板**（以及它那条端到端的路）——面板现在
  渲染在**主区**，这些约定照旧适用。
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
  ★ **suggest 那条通道有时把中文回成字面量 `\uXXXX`**（2026-09-19 实测：整个响应是
  纯 ASCII，`v_hint="sh~513500~\u6807\u666e500ETF\u535a\u65f6~…"`；同一天之前量到的是
  真 GBK 中文，**两种形状都得认**）。这是**载荷格式**问题、**不是编码问题**——字节
  本来就全是 ASCII，`_decode` 那条回退链永远救不了它，别往那个方向查。还原在
  `web_source._unescape`（`_parse_hits` 里只对名称段用）。不管它的话：搜索候选和
  「已识别」显示一串 `\u6807\u666e500ETF\u535a\u65f6`、**不报错**，而且
  `names._remember` 会把这串东西原样写进 `data/cache/names.csv`（下次搜到同一只
  会被覆盖，不用手删）。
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
