"""交互层：Streamlit 本地 Web 界面。

## ★ 这个文件必须保持为空（只有文档字符串）

`quant/ui/` 下面分成两类模块，边界是有意的：

* **纯 Python**：`schema.py`（参数 schema）、`presets.py`（预设与常量）、
  `keys.py`（控件键）、`runner.py`（配置 → 引擎 → 结果）、`sweep.py`
  （参数网格）、`browse.py`（一只标的的行情与标记）。这些**不 import
  streamlit**。
* **界面**：`widgets.py`、`views.py`、`app.py`。只有它们 import streamlit。

原因很具体：Streamlit 应用极难做单元测试，但"把界面配置翻译成引擎调用"
这段真正的逻辑抽出来之后就是普通函数。`tests/test_ui_runner.py` 里那十几条
最有牙的断言全部跑在 `runner.py` 上，**不依赖 streamlit**——所以即使 UI
依赖装不上（Python 3.14 上这完全可能），核心保证依然成立。

一旦这个 `__init__.py` import 了 `widgets` 或 `app`，`import quant.ui.runner`
就会连带把 streamlit 拖进来，上面那些测试会集体退化成 import-skip，
保证就没了。**所以这里什么都不能 import。**
"""
