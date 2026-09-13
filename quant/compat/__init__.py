"""旧语义兼容层。

里面的东西**只为对账而存在**，任何一份真实回测都不该用它。
命名上刻意带 `Legacy` 前缀，是为了在代码审查里一眼看出"这里在读旧行为"。
"""

from .legacy import (
    LEGACY_COST,
    LEGACY_RULES,
    LegacyCycleRule,
    LegacyDiversification,
    LegacyMomentumStrategy,
    legacy_engine_kwargs,
)

__all__ = [
    "LEGACY_COST",
    "LEGACY_RULES",
    "LegacyCycleRule",
    "LegacyDiversification",
    "LegacyMomentumStrategy",
    "legacy_engine_kwargs",
]
