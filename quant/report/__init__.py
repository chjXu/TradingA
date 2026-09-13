"""呈现层：把回测结果画成图、排成表。

这一层**只负责把已经算好的数字变好看**，不做任何计算，也不算指标——
指标归 `quant.analytics`，这里只取它的输出并排版。

两条边界，都是有意的：

* **不 import streamlit。** 于是图表与表格可以在 pytest 里直接构造和断言，
  不必起一个 Web 服务器。
* **不 import `matplotlib.pyplot`。** pyplot 维护一个全局 figure 注册表
  （`Gcf`），`plt.subplots()` 造出来的图不会被垃圾回收。Streamlit 每次
  交互都重跑整个脚本，用 pyplot 的话一个长会话会攒下几百张图。改用
  `matplotlib.figure.Figure`——它自带 `FigureCanvasBase`，`savefig` 与
  `st.pyplot` 都直接可用（本机 matplotlib 3.11.2 实测）。

`import quant.report` **不会**改动全局 `rcParams`。需要中文字体时显式调
`quant.report.style.apply_style()`，或直接用 `figures.*`（它们会自己确保
样式已配好，幂等）。
"""

from __future__ import annotations

from .style import apply_style, missing_glyphs, resolve_cjk_font

__all__ = ["apply_style", "missing_glyphs", "resolve_cjk_font"]
