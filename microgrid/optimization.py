"""问题1的确定性日规划，以及问题2–4共用的随机规划。"""

from dataclasses import dataclass

import numpy as np

from .data import DT

ETA = 0.90
POWER_MAX = 5000.0
SOC_MIN, SOC_MAX = 1200.0, 10800.0
JANUARY_SOC = 6000.0
FEBRUARY_SOC = 7950.0
TERMINAL_VALUE = 1.40
RISK_WEIGHT, CVAR_LEVEL = 0.05, 0.95
UP_RATE, DOWN_RATE, EMERGENCY_RATE = 1.5, 0.5, 5.0
INF = np.inf


@dataclass
class Schedule:
    """优化窗口内的购电与储能计划，每个数组按时段排列。

    主要字段
        purchase、charge、discharge 依次为购电、充电、放电功率（kW）。
        soc 是每个时段结束时的计划储电量（kWh）。
    """

    purchase: np.ndarray
    charge: np.ndarray
    discharge: np.ndarray
    soc: np.ndarray


def solve_daily_cycle(price, load, pv, soc0=JANUARY_SOC):
    """用 PuLP/CBC 求单日最低购电费用，并令日末储电量等于日初。

    参数
        price 是各时段电价（元/kWh）。
        load、pv 分别是与电价对齐的负载和预测光伏功率（kW）。
        soc0 是 0:00 的储电量（kWh），默认为 6000。

    返回包含购电、充放电和储电量轨迹的 Schedule。
    """

    from pulp import LpMinimize, LpProblem, LpStatus, LpVariable, PULP_CBC_CMD, lpSum

    slots = range(len(price))
    grid = [LpVariable(f"P_grid_{t}", lowBound=0) for t in slots]
    charge = [LpVariable(f"P_ch_{t}", 0, POWER_MAX) for t in slots]
    discharge = [LpVariable(f"P_dis_{t}", 0, POWER_MAX) for t in slots]
    spill = [LpVariable(f"P_spill_{t}", lowBound=0) for t in slots]
    soc = [LpVariable(f"E_{t}", SOC_MIN, SOC_MAX) for t in slots]
    model = LpProblem("Microgrid_Daily_Planning", LpMinimize)
    model += lpSum(grid[t] * DT * float(price[t]) for t in slots)
    previous = soc0
    for t in slots:
        model += float(pv[t]) - spill[t] + discharge[t] + grid[t] == float(load[t]) + charge[t]
        model += soc[t] == previous + ETA * DT * charge[t] - DT / ETA * discharge[t]
        model += spill[t] <= float(pv[t])
        previous = soc[t]
    model += soc[-1] == soc0
    status = model.solve(PULP_CBC_CMD(msg=False))
    if LpStatus[status] != "Optimal":
        raise RuntimeError(f"问题1求解失败，CBC 状态为 {LpStatus[status]}")
    return Schedule(*(np.array([v.value() for v in variables])
                      for variables in (grid, charge, discharge, soc)))


class SparseLP:
    """按变量组和约束块组装 HiGHS 的行稀疏矩阵。"""

    def __init__(self):
        """创建空模型，从第 0 个变量编号起依次登记变量和约束。"""

        self.size = 0
        self.variable_blocks = []
        self.row_blocks = []

    def variables(self, shape, *, cost=0.0, lower=0.0, upper=INF):
        """登记一组决策变量，并返回形状相同的变量编号数组。

        参数
            shape 是变量组的大小或形状，如 144 或（场景数，时段数）。
            cost 是目标函数中这组变量的系数。
            lower、upper 是变量的取值下限和上限。

        系数和上下限可以用单个值，也可以按变量分别指定。
        """

        indices = np.arange(self.size, self.size + int(np.prod(shape)), dtype=np.int32)
        self.size += indices.size
        self.variable_blocks.append(tuple(
            np.broadcast_to(value, shape).ravel() for value in (cost, lower, upper)
        ))
        return indices.reshape(shape)

    def rows(self, columns, coefficients, upper, *, lower=-INF):
        """登记一批线性约束，每行约束限定变量加权和的取值范围。

        参数
            columns 是二维的变量编号表，每行对应一条约束。
            coefficients 与 columns 对应，给出每个变量的权重。
            lower、upper 是每条约束的下限和上限。两者相等时表示等式。
        """

        columns = np.asarray(columns, dtype=np.int32)
        row_count, width = columns.shape
        self.row_blocks.append((
            np.broadcast_to(lower, row_count), np.broadcast_to(upper, row_count),
            np.full(row_count, width, dtype=np.int32), columns.ravel(),
            np.broadcast_to(coefficients, columns.shape).ravel(),
        ))

    def solve(self):
        """将已登记的变量和约束交给 HiGHS，按变量编号顺序返回最优解。"""

        from highspy import Highs, HighsModelStatus

        cost, lower, upper = (np.concatenate(blocks) for blocks in zip(*self.variable_blocks))
        row_lower, row_upper, widths, columns, values = (
            np.concatenate(blocks) for blocks in zip(*self.row_blocks)
        )
        starts = np.cumsum(widths, dtype=np.int32) - widths
        solver = Highs()
        solver.setOptionValue("output_flag", False)
        solver.setOptionValue("presolve", "on")
        empty_index = np.empty(0, dtype=np.int32)
        solver.addCols(self.size, cost, lower, upper, 0, empty_index, empty_index, np.empty(0))
        solver.addRows(len(row_lower), row_lower, row_upper, len(values), starts, columns, values)
        solver.run()
        status = solver.getModelStatus()
        if status != HighsModelStatus.kOptimal:
            raise RuntimeError(f"HiGHS 求解失败，状态为 {solver.modelStatusToString(status)}")
        return np.asarray(solver.getSolution().col_value)


def add_storage_balance(model, soc, charge, discharge, soc0):
    """把储电量递推加入模型，计入每个时段充电和放电的效率损耗。

    参数
        model 是要添加约束的 SparseLP。
        soc、charge、discharge 是时段末储电量、充电功率、放电功率的变量编号。
        soc0 是窗口开始时的实际储电量（kWh）。
    """

    model.rows([[soc[0], charge[0], discharge[0]]], [1, -ETA * DT, DT / ETA], soc0, lower=soc0)
    model.rows(np.column_stack((soc[1:], soc[:-1], charge[1:], discharge[1:])),
               [1, -1, -ETA * DT, DT / ETA], 0, lower=0)


def solve_stochastic_dispatch(scenarios, soc0, *, original_plan=None, fixed_commitment=None,
                              risk_weight=RISK_WEIGHT):
    """在联合场景下优化购电与储能，权衡平均成本、尾部风险和窗口末储电价值。

    参数
        scenarios 提供窗口内各场景的负载、光伏和电价。
        soc0 是窗口开始时的实际储电量（kWh）。
        original_plan 是日内窗口中当日剩余时段的 0:00 原购电计划（kW）。
            日初规划用 None，日内调整用它作为上调和下调的结算基准。
        fixed_commitment 指定当日剩余时段已承诺的购电功率（kW）。
            传入后固定当日承诺并重算储能及次日前瞻，传 None 时允许调整当日承诺。
        risk_weight 是 CVaR（高成本场景的平均损失）的权重，0 表示只计常规目标。

    返回覆盖整个优化窗口的 Schedule，含用于计算跨日储能价值的次日前瞻时段。
    """

    model = SparseLP()
    count, horizon = scenarios.load.shape
    remaining = 0 if original_plan is None else len(original_plan)
    price = scenarios.price
    scenario_price = np.broadcast_to(price, (count, horizon))
    mean_price = price if price.ndim == 1 else price.mean(axis=0)

    if remaining:
        original_plan = np.maximum(original_plan, 0.0)
        plus_min, plus_max, minus_min, minus_max = 0.0, INF, 0.0, original_plan
        if fixed_commitment is not None:
            change = fixed_commitment - original_plan
            plus_min = plus_max = np.maximum(change, 0)
            minus_min = minus_max = np.maximum(-change, 0)
        plus = model.variables(remaining, cost=UP_RATE * mean_price[:remaining] * DT,
                               lower=plus_min, upper=plus_max)
        minus = model.variables(remaining, cost=-DOWN_RATE * mean_price[:remaining] * DT,
                                lower=minus_min, upper=minus_max)
    plan = model.variables(horizon - remaining, cost=mean_price[remaining:] * DT)
    charge = model.variables(horizon, upper=POWER_MAX)
    discharge = model.variables(horizon, upper=POWER_MAX)
    soc = model.variables(horizon, cost=np.r_[np.zeros(horizon - 1), -TERMINAL_VALUE],
                          lower=SOC_MIN, upper=SOC_MAX)
    use = model.variables((count, horizon))
    emergency_cost = EMERGENCY_RATE * scenario_price * DT
    emergency = model.variables((count, horizon), cost=emergency_cost / count)
    spill = model.variables((count, horizon), upper=scenarios.pv)

    # 母线功率平衡，计划与储能动作跨场景共享。
    balance = (scenarios.load - scenarios.pv).ravel()
    model.rows(np.column_stack((np.tile(charge, count), np.tile(discharge, count),
                                use.ravel(), emergency.ravel(), spill.ravel())),
               [-1, 1, 1, 1, -1], balance, lower=balance)

    # 当天取电上限为原计划 + 上调 - 下调，次日辅助时段用新计划。
    if remaining:
        model.rows(np.column_stack((use[:, :remaining].ravel(), np.tile(plus, count),
                                    np.tile(minus, count))),
                   [1, -1, 1], np.tile(original_plan, count))
    model.rows(np.column_stack((use[:, remaining:].ravel(), np.tile(plan, count))), [1, -1], 0)
    add_storage_balance(model, soc, charge, discharge, soc0)

    if risk_weight:
        risk_level = model.variables(1, cost=risk_weight, lower=-INF)
        excess = model.variables(count, cost=risk_weight / (1 - CVAR_LEVEL) / count)
        shared_indices, shared_costs = plan, scenario_price[:, remaining:] * DT
        original_cost = 0.0
        if remaining:
            same_day_price = scenario_price[:, :remaining]
            shared_indices = np.r_[plus, minus, plan]
            shared_costs = np.column_stack((UP_RATE * same_day_price * DT,
                                            -DOWN_RATE * same_day_price * DT, shared_costs))
            # 波动电价下，0:00原计划费随场景而变，须计入 CVaR。
            if price.ndim == 2:
                original_cost = (same_day_price @ original_plan) * DT
        indices = np.column_stack((np.broadcast_to(shared_indices, shared_costs.shape),
                                   emergency, np.tile(risk_level, count), excess))
        coefficients = np.column_stack((shared_costs, emergency_cost, -np.ones((count, 2))))
        model.rows(indices, coefficients, -original_cost)

    solution = model.solve()
    purchase = solution[plan]
    if remaining:
        purchase = np.r_[original_plan + solution[plus] - solution[minus], purchase]
    return Schedule(np.maximum(purchase, 0.0), solution[charge], solution[discharge], solution[soc])
