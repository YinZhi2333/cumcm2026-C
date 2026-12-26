"""按日滚动生成购电承诺，逐时段执行并用真实电价结算。"""

from dataclasses import dataclass
from datetime import date

import numpy as np

from .data import DT, SLOTS, SLOTS_PER_HOUR, WINDOW_DAYS, Scenarios
from .data import day_ahead_scenarios, intraday_scenarios
from .optimization import DOWN_RATE, EMERGENCY_RATE, ETA, FEBRUARY_SOC, JANUARY_SOC
from .optimization import POWER_MAX, SOC_MAX, SOC_MIN, UP_RATE, solve_stochastic_dispatch


@dataclass
class Execution:
    """一天 144 个时段的实际执行记录。

    主要字段
        used、emergency、spill 分别是计划取电、紧急购电和弃光功率（kW）。
        charge、discharge 是实际充、放电功率（kW）。
        soc 是每个时段结束时的实际储电量（kWh）。
    """

    used: np.ndarray
    emergency: np.ndarray
    spill: np.ndarray
    charge: np.ndarray
    discharge: np.ndarray
    soc: np.ndarray

    @classmethod
    def empty(cls):
        """为一天初始化全零的执行记录，留待回测逐段填写。"""

        return cls(*(np.zeros(SLOTS) for _ in range(6)))


@dataclass
class DayResult:
    """单日购电、储能及费用的回测结果。

    主要字段
        date 是回测日期，original、commitment 分别是原计划和最终购电承诺（kW）。
        issue 记录每个时段的承诺最后在几点更新，0 表示沿用日初计划。
        metered 是实际执行记录，soc0 是日初储电量（kWh）。
        plan_fee、adjustment_fee、emergency_fee 是三项实际结算费用（元）。
        price_forecast 是各执行时段采用的价格预测，固定电价时为 None。
    """

    date: date
    original: np.ndarray
    commitment: np.ndarray
    issue: np.ndarray
    metered: Execution
    soc0: float
    plan_fee: float
    adjustment_fee: float
    emergency_fee: float
    price_forecast: np.ndarray | None

    @property
    def total_fee(self):
        """返回计划购电费、调整结算费和紧急购电费的合计（元）。"""

        return self.plan_fee + self.adjustment_fee + self.emergency_fee


def execute_block(load, pv, commitment, schedule, soc, metered, start=0, stop=SLOTS):
    """根据实测负载和光伏，修正一段时间内的充放电并记录紧急购电。

    参数
        load、pv、commitment 是当日全长的实测负载、光伏和购电承诺（kW）。
        schedule 是从本段起点开始的优化计划，提供计划充放电功率（kW）。
        soc 是本段开始时的实际储电量（kWh）。
        metered 是当日执行记录，本段的实际动作和储电量会写入其中。
        start、stop 是当日的时段下标，执行范围为 [start, stop)。

    返回本段结束时的实际储电量（kWh），供下一段使用。
    """

    for t in range(start, stop):
        max_charge = min(POWER_MAX, max(0.0, (SOC_MAX - soc) / (ETA * DT)))
        max_discharge = min(POWER_MAX, max(0.0, (soc - SOC_MIN) * ETA / DT))
        net = schedule.discharge[t - start] - schedule.charge[t - start]
        charge = min(max(-net, 0.0), max_charge)
        discharge = min(max(net, 0.0), max_discharge)
        residual = load[t] + charge - pv[t] - discharge
        used = emergency = spill = 0.0
        if residual >= 0:
            # 先用计划电，再减少充电、增加放电，最后紧急购电。
            used = min(commitment[t], residual)
            residual -= used
            if residual > 1e-9:
                reduction = min(charge, residual)
                charge -= reduction
                residual -= reduction
            if residual > 1e-9:
                extra = min(max_discharge - discharge, residual)
                discharge += extra
                residual -= extra
            emergency = max(residual, 0.0)
        else:
            # 先减少放电，再吸收多余光伏，最后弃光。
            surplus = -residual
            reduction = min(discharge, surplus)
            discharge -= reduction
            surplus -= reduction
            if surplus > 1e-9:
                extra = min(max_charge - charge, surplus)
                charge += extra
                surplus -= extra
            spill = max(surplus, 0.0)

        soc = min(max(soc + ETA * charge * DT - discharge / ETA * DT, SOC_MIN), SOC_MAX)
        balance = pv[t] - spill + discharge + used + emergency - load[t] - charge
        if abs(balance) > 1e-5:
            raise RuntimeError(f"第{t + 1}个10分钟时段的实际功率不平衡")
        metered.used[t], metered.emergency[t], metered.spill[t] = used, emergency, spill
        metered.charge[t], metered.discharge[t], metered.soc[t] = charge, discharge, soc
    return soc


def adjustment_quantities(original, commitment):
    """逐时段比较原计划 original 和最终承诺 commitment，返回上调量和下调量。

    两个输入须以相同单位表示，返回值沿用该单位。下调量以正数表示。
    """

    change = commitment - original
    return np.maximum(change, 0.0), np.maximum(-change, 0.0)


def january_warmup(data):
    """从 1 月 1 日的 6000 kWh 出发，滚动计算问题 4-2 的 2 月 1 日初始储电量。

    参数 data 提供一月的实测负载、光伏和逐日波动电价。规划窗口最多三天，
    到一月月底截断，每次仅执行当天。
    """

    february = data.dates.get_loc("2025-02-01")
    soc = JANUARY_SOC
    for day in range(february):
        window = slice(day, min(day + WINDOW_DAYS, february))
        scenarios = Scenarios(*(series[window].reshape(1, -1)
                                for series in (data.load, data.pv, data.price)))
        schedule = solve_stochastic_dispatch(scenarios, soc, risk_weight=0.0)
        soc = execute_block(data.load[day], data.pv[day], schedule.purchase,
                            schedule, soc, Execution.empty())
    return soc


def run_backtest(data, forecasts, *, initial_soc=FEBRUARY_SOC, update_hours=None,
                 dispatch_step=24, verbose=True):
    """从 2 月 1 日逐日规划、执行和结算，返回按日期排列的 DayResult 列表。

    参数
        data、forecasts 分别提供全年实测数据和所需预测。
        initial_soc 是 2 月 1 日 0:00 的实际储电量（kWh）。
        update_hours 是允许改变购电承诺的日内整点。None 使用历史光伏均值，
            空元组使用 0:00 正式光伏预报并沿用日初购电承诺。
        dispatch_step 是定期重算储能方案的间隔（小时）。24 表示仅在日初
            和购电更新时重算，1 表示每小时重算。
        verbose 控制是否打印每月的回测进度。
    """

    published_pv = update_hours is not None
    updates = set(update_hours or ())
    boundaries = sorted(set(range(0, 24, dispatch_step)) | updates | {24})
    first_day = data.dates.get_loc("2025-02-01")
    results = []
    soc = initial_soc

    for day in range(first_day, len(data.dates)):
        soc0 = soc
        scenarios = day_ahead_scenarios(data, forecasts, day, published_pv=published_pv)
        schedule = solve_stochastic_dispatch(scenarios, soc)
        original = schedule.purchase[:SLOTS]
        commitment = original.copy()
        issue = np.zeros(SLOTS, dtype=int)
        metered = Execution.empty()
        last_update = 0
        price_forecast = None if forecasts.price is None else forecasts.price[day].copy()

        for hour, next_hour in zip(boundaries, boundaries[1:]):
            start, stop = hour * SLOTS_PER_HOUR, next_hour * SLOTS_PER_HOUR
            if hour:
                scenarios = intraday_scenarios(data, forecasts, day, hour)
                if price_forecast is not None:
                    price_forecast[start:stop] = scenarios.price_point[:stop - start]
                allowed = hour in updates
                schedule = solve_stochastic_dispatch(
                    scenarios, soc, original_plan=original[start:],
                    fixed_commitment=None if allowed else commitment[start:],
                )
                if allowed:
                    commitment[start:] = schedule.purchase[:SLOTS - start]
                    last_update = hour
            issue[start:stop] = last_update
            soc = execute_block(data.load[day], data.pv[day], commitment, schedule,
                                soc, metered, start, stop)

        # 对每个时段结算最终生效的承诺，调整量始终相对0:00原计划。
        real_price = data.price if data.price.ndim == 1 else data.price[day]
        up, down = adjustment_quantities(original, commitment)
        results.append(DayResult(
            data.dates[day].date(), original, commitment, issue, metered, soc0,
            float(real_price @ original * DT),
            float(real_price @ (UP_RATE * up - DOWN_RATE * down) * DT),
            float(real_price @ metered.emergency * DT * EMERGENCY_RATE),
            price_forecast,
        ))
        if verbose and (data.dates[day].day == 1 or day == len(data.dates) - 1):
            print(f"已回测至 {data.dates[day].date()}，日末储电量 {soc:.2f} kWh", flush=True)
    return results
