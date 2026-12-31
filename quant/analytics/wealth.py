"""按月末现金流推演长期目标。参数由用户指定，不使用定投回放的历史收益率。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from ..exceptions import ConfigError


@dataclass(frozen=True)
class Plan:
    monthly: float = 3000.
    initial: float = 0.
    years: int = 15
    goal: float = 1_000_000.
    annual: float = .05
    inflation: float = .02
    step: float = 0.
    shock: float = .25

    def __post_init__(self):
        if (type(self.years) is not int or not 1 <= self.years <= 50
                or not 0 <= self.initial <= 1e10 or not 0 <= self.monthly <= 1e7
                or not 0 < self.goal <= 1e11 or not -.3 <= self.annual <= .3
                or not -.05 <= self.inflation <= .2 or not 0 <= self.step <= .2
                or not 0 <= self.shock < 1):
            raise ConfigError("请检查规划年限、金额、收益、通胀和压力参数。")


def _project(plan, name, rate, *, drop=0, pause=0):
    factor = (1+rate)**(1/12)
    months = 12*plan.years
    target = plan.goal*(1+plan.inflation)**plan.years
    # 分开累计期初资产与每一元起始月供，便于在完全相同的时点和压力路径下反求月供。
    capital, units, deposits = plan.initial, 0., plan.initial
    rows = []
    reached = 0 if plan.initial >= plan.goal else None
    for month in range(1, months+1):
        year = (month-1)//12+1
        scale = (1+plan.step)**(year-1) if year != pause else 0.
        multiplier = factor*(1-plan.shock if month == drop else 1.)
        capital *= multiplier
        units = units*multiplier+scale
        payment = plan.monthly*scale
        deposits += payment
        total = capital+plan.monthly*units
        real = total/(1+plan.inflation)**(month/12)
        if reached is None and real >= plan.goal-1e-7:
            reached = month
        rows.append(dict(month=month, payment=payment, deposits=deposits,
                         total=total, real=real, gain=total-deposits,
                         target=plan.goal*(1+plan.inflation)**(month/12)))
    if capital >= target:
        required = 0.
    elif units == 0:
        required = None
    else:
        required = max(0., (target-capital)/units)
    return dict(name=name, rate=rate, shock_month=drop, pause_year=pause, payment=required,
                total=total, real=real, target=target, gap=real-plan.goal, deposits=deposits,
                gain=total-deposits, first=reached, achieved=real >= plan.goal-1e-7), rows


def project(plan):
    scenarios, paths = [], {}
    middle = (plan.years+1)//2
    for name, rate, drop, pause in (
        ("基准假设", plan.annual, 0, 0),
        ("收益低 3 个百分点", plan.annual-.03, 0, 0),
        ("收益高 3 个百分点", plan.annual+.03, 0, 0),
        ("零收益", 0., 0, 0),
        ("首年末下跌", plan.annual, 12, 0),
        ("末年末下跌", plan.annual, plan.years*12, 0),
        ("中途停投一年", plan.annual, 0, middle),
    ):
        item, rows = _project(plan, name, rate, drop=drop, pause=pause)
        scenarios.append(item)
        paths[name] = rows
    return dict(plan=asdict(plan), scenarios=scenarios, paths=paths)


def money_rate(contributions, end, equity):
    """仅有期初或追加投入和一次末值的现金流。用实际日数与 365 天年基求资金加权收益。"""
    flows = [((end-day).days/365., amount) for day, amount in contributions]
    if (not flows or max(t for t, _ in flows) < 1 or equity <= 0
            or any(t < 0 or x <= 0 for t, x in flows)):
        return None
    if sum(x for t, x in flows if t == 0) >= equity:
        return None
    # 在 log(1+r) 上二分，现金流全为正投入时终值严格单调。
    def fv(x):
        return sum(v*math.exp(min(x*t, 650.)) for t, v in flows)
    low, high = -35., 35.
    if fv(low) > equity or fv(high) < equity:
        return None
    for _ in range(100):
        mid = (low+high)/2
        if fv(mid) > equity:
            high = mid
        else:
            low = mid
    return math.expm1((low+high)/2)
