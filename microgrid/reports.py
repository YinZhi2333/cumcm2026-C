"""填充官方结果模板，并汇总论文所需的表格。"""

from argparse import ArgumentParser
from csv import writer
from itertools import chain, combinations

import numpy as np
from openpyxl import load_workbook

from .backtest import adjustment_quantities, run_backtest
from .data import DT, ROOT, SLOTS, SLOTS_PER_HOUR, UPDATE_HOURS
from .optimization import DOWN_RATE, JANUARY_SOC, UP_RATE

OUTPUT = ROOT / "output"
REPORT_DATES = {"03-20", "06-21", "09-23", "12-21"}
REPORT_SLOTS = [h * SLOTS_PER_HOUR for h in (10, 12, 14, 16, 18, 20)]
STORAGE_BLOCK = 4 * SLOTS_PER_HOUR
FEE_HEADERS = ("计划购电费", "调整结算费", "紧急购电费", "总购电费")


def clock(slot):
    """把自午夜起的 10 分钟边界编号 slot 转成时刻，例如 144 对应 24:00。"""

    hour, offset = divmod(slot, SLOTS_PER_HOUR)
    return f"{hour}:{offset * 10:02d}"


def interval(start, stop):
    """将起点编号 start 和结束边界编号 stop 转成时段标签，如 0:00-0:10。"""

    return f"{clock(start)}-{clock(stop)}"


SLOT_LABELS = [interval(t, t + 1) for t in range(SLOTS)]


def storage_rows(charge, discharge, soc0, soc_end):
    """生成六个 4 小时时段的充放电量汇总，并填入日初和日末储电量。

    参数
        charge、discharge 是当日 144 个时段的充、放电功率（kW）。
        soc0、soc_end 分别是 0:00 和 24:00 的储电量（kWh）。

    每行依次给出时间段、充电量、放电量、储电量时刻和储电量。电量单位为 kWh。
    """

    soc_entries = [("0:00", soc0), ("24:00", soc_end)]
    for i, start in enumerate(range(0, SLOTS, STORAGE_BLOCK)):
        stop = start + STORAGE_BLOCK
        hour, soc = soc_entries[i] if i < len(soc_entries) else (None, None)
        yield (interval(start, stop), charge[start:stop].sum() * DT,
               discharge[start:stop].sum() * DT, hour, soc)


def emergency_rows(day, power):
    """把连续发生的紧急购电合并成一条记录，并累计该区间的购电量（kWh）。

    参数 day 是交易日期，power 是当日各时段的紧急购电功率（kW）。
    """

    energy = power * DT
    active = energy > 1e-7
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    stops = np.flatnonzero(active & ~np.r_[active[1:], False]) + 1
    for index, (start, stop) in enumerate(zip(starts, stops)):
        yield day if index == 0 else None, interval(start, stop), energy[start:stop].sum()


def fill_rows(sheet, rows, start=2):
    """从指定行填入 Excel 数据，并清理模板中多余的尾部示例行。

    参数
        sheet 是要填充的 openpyxl 工作表。
        rows 是逐行提供数据的可迭代对象，每行从第 1 列写起。
        start 是起始行号，从 1 计数。默认从表头下方的第 2 行开始。
    """

    last = start - 1
    for last, row in enumerate(rows, start):
        for col, value in enumerate(row, 1):
            sheet.cell(last, col).value = value
    if sheet.max_row > last:
        sheet.delete_rows(last + 1, sheet.max_row - last)


def add_sheet(book, name, headers):
    """在工作簿 book 中创建名为 name 的工作表，填入首行列名 headers 并返回该表。"""

    sheet = book.create_sheet(name)
    sheet.append(headers)
    return sheet


def save_result(book, name):
    """把工作簿 book 保存到 output/，用 name 作为文件主名，再关闭工作簿。"""

    OUTPUT.mkdir(exist_ok=True)
    path = OUTPUT / f"{name}.xlsx"
    book.save(path)
    book.close()
    print(f"结果已保存至 {path}")


def write_daily_result(schedule, price):
    """填充问题 1 的购电与储能模板，补充指定时段和全天购电费。

    参数
        schedule 是求解得到的单日购电、充放电和储电量计划。
        price 是当天各时段的电价（元/kWh），用于汇总购买费用。
    """

    book = load_workbook(ROOT / "result" / "result1.xlsx")
    energy = schedule.purchase * DT
    fill_rows(book["计划购电量"], ((label, round(amount, 4))
                                  for label, amount in zip(SLOT_LABELS, energy)))
    fill_rows(book["充放电量"], storage_rows(schedule.charge, schedule.discharge,
                                           JANUARY_SOC, schedule.soc[-1]))
    detail = add_sheet(book, "充放电量_10分钟", ("时间段", "充电量", "放电量", "储电量"))
    for row in zip(SLOT_LABELS, schedule.charge * DT, schedule.discharge * DT, schedule.soc):
        detail.append(row)
    summary = add_sheet(book, "指定时段汇总", ("时间段", "购电量（kWh）"))
    for slot in REPORT_SLOTS:
        summary.append((SLOT_LABELS[slot], energy[slot]))
    summary.append(("全天购电量（kWh）", energy.sum()))
    summary.append(("全天购电费（元）", price @ energy))
    save_result(book, "result1")


def write_purchase_sheet(sheet, results, *, adjusted=False):
    """按每日一行填写各时段购电量（kWh）及全天购电量和费用。

    参数
        sheet 是计划购电量或调整购电量工作表。
        results 是逐日回测结果，包含时段功率和费用。
        adjusted 为 False 时写 0:00 原计划及计划费，为 True 时写最终承诺
            及计划费与调整结算费之和。
    """

    def purchase_rows():
        """按外层的 adjusted 设置，将 results 转成工作表所需的数据行。"""

        for row in results:
            energy = (row.commitment if adjusted else row.original) * DT
            fee = row.plan_fee + row.adjustment_fee if adjusted else row.plan_fee
            yield row.date, *energy, energy.sum(), fee

    header = ("日期\\时间", *SLOT_LABELS, "全天购电量", "全天购电费")
    fill_rows(sheet, chain([header], purchase_rows()), start=1)


def write_annual_result(name, data, forecasts, results):
    """将全年回测写入赛题模板，附上费用汇总、逐时明细和预测误差。

    参数
        name 是模板及输出文件的主名，如 result4-3。
        data 提供逐时明细中的实测负载、光伏和结算电价。
        forecasts 提供用于评估误差的预测数据。
        results 是 run_backtest 返回的逐日结果。
    """

    book = load_workbook(ROOT / "result" / f"{name}.xlsx")
    write_purchase_sheet(book["计划购电量"], results)
    adjusted = "调整购电量" in book.sheetnames
    if adjusted:
        write_purchase_sheet(book["调整购电量"], results, adjusted=True)
    fill_rows(book["充放电量"], (
        (result.date if i == 0 else None, *values)
        for result in results for i, values in enumerate(storage_rows(
            result.metered.charge, result.metered.discharge, result.soc0, result.metered.soc[-1]
        ))
    ))
    fill_rows(book["紧急购电量"], (row for result in results
                                   for row in emergency_rows(result.date, result.metered.emergency)))
    summary = add_sheet(
        book, "费用汇总", ("日期", "计划购电量", "最终承诺购电量", "实用计划电量", "未用电量",
                          "未用率（%）", "紧急购电量", "弃光量", *FEE_HEADERS),
    )
    specified = add_sheet(book, "指定日期汇总", ("日期", *(SLOT_LABELS[t] for t in REPORT_SLOTS),
                                             "全天计划购电量", "全天计划购电费"))
    detail = add_sheet(book, "逐时明细", (
        "日期", "时段", "电价（元/kWh）", "负载（kW）", "光伏（kW）", "原计划（kW）",
        "最终承诺（kW）", "计划取电（kW）", "紧急购电（kW）", "弃光（kW）", "充电（kW）",
        "放电（kW）", "储电量（kWh）",
    ))
    adjustments = add_sheet(book, "调整明细", (
        "日期", "生效预报时刻", "交易时段", "原计划（kWh）", "最终承诺（kWh）",
        "上调量（kWh）", "下调量（kWh）", "电价（元/kWh）", "结算费用（元）",
    )) if adjusted else None

    for row in results:
        day = data.dates.get_loc(row.date.isoformat())
        price = data.price if data.price.ndim == 1 else data.price[day]
        actual = row.metered
        plan, final, used = (series.sum() * DT for series in (row.original, row.commitment, actual.used))
        unused = max(0, final - used)
        summary.append((row.date, plan, final, used, unused, 100 * unused / final if final else 0,
                        actual.emergency.sum() * DT, actual.spill.sum() * DT,
                        row.plan_fee, row.adjustment_fee, row.emergency_fee, row.total_fee))
        if row.date.strftime("%m-%d") in REPORT_DATES:
            specified.append((row.date, *(row.original[REPORT_SLOTS] * DT), plan, row.plan_fee))
        up, down = adjustment_quantities(row.original, row.commitment)
        up, down = up * DT, down * DT
        for t, label in enumerate(SLOT_LABELS):
            detail.append((row.date, label, price[t], data.load[day, t], data.pv[day, t],
                           row.original[t], row.commitment[t], actual.used[t], actual.emergency[t],
                           actual.spill[t], actual.charge[t], actual.discharge[t], actual.soc[t]))
            if adjustments is not None and (up[t] > 0 or down[t] > 0):
                adjustments.append((row.date, f"{row.issue[t]}:00", label, row.original[t] * DT,
                                    row.commitment[t] * DT, up[t], down[t], price[t],
                                    price[t] * (UP_RATE * up[t] - DOWN_RATE * down[t])))

    write_forecast_metrics(book, data, forecasts, results, adjusted)
    totals = [sum(column) for column in zip(*summary.iter_rows(min_row=2, min_col=2, values_only=True))]
    totals[4] = 100 * totals[3] / totals[1] if totals[1] else 0
    summary.append(("合计", *totals))
    save_result(book, name)


def write_forecast_metrics(book, data, forecasts, results, adjusted):
    """计算回测期内负载、光伏及可用的电价预测的 MAE 和 RMSE，并写入工作簿。

    参数
        book 是接收预测评估表的工作簿。
        data、forecasts 分别提供用来比较的实测值和预测值。
        results 提供回测起始日及各时段采用的日内电价预测。
        adjusted 表示是否按日内调整策略的口径评估正式光伏预报和可用的日内电价预测。
    """

    start = data.dates.get_loc(results[0].date.isoformat())
    pv = data.pv_bulletins[:, 0] if adjusted else forecasts.pv_mean
    errors = [
        ("负载 LightGBM（kW）", forecasts.load[start:] - data.load[start:]),
        ("光伏预报（kW）" if adjusted else "光伏前7天均值（kW）", pv[start:] - data.pv[start:]),
    ]
    if forecasts.price is not None:
        actual = data.price[start:]
        errors.extend((
            ("0:00 电价 LightGBM（元/kWh）", forecasts.price[start:] - actual),
            ("上周同日同时刻电价（元/kWh）", data.price[start - 7:-7] - actual),
        ))
        if adjusted:
            errors.append(("日内电价 LightGBM（元/kWh）",
                           np.stack([row.price_forecast for row in results]) - actual))
    sheet = add_sheet(book, "预测评估", ("方法", "MAE", "RMSE"))
    for name, error in errors:
        sheet.append((name, np.abs(error).mean(), np.sqrt(np.square(error).mean())))


def compare_updates_requested():
    """读取命令行参数，返回用户是否传入了 --compare-updates。"""

    parser = ArgumentParser()
    parser.add_argument("--compare-updates", action="store_true", help="按论文附录比较预报更新组合")
    return parser.parse_args().compare_updates


def write_strategy_comparison(name, data, forecasts, main_results, *, dispatch_step=24):
    """将不同购电更新时刻组合的回测费用与紧急购电量写入 CSV。

    参数
        name 是输出文件主名，如 result3。
        data、forecasts 是所有策略共用的实测数据和预测数据。
        main_results 是已执行的 6、12、18 时全部更新策略的结果，可直接复用。
        dispatch_step 是各策略共用的储能重新调度间隔（小时）。
    """

    strategies = [UPDATE_HOURS[:size] for size in range(len(UPDATE_HOURS) + 1)]
    if data.price.ndim == 2:
        strategies = [hours for size in range(len(UPDATE_HOURS) + 1)
                      for hours in combinations(UPDATE_HOURS, size)]
    path = OUTPUT / f"{name}_预报更新策略比较.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        csv = writer(stream)
        csv.writerow(("购电更新时刻", *FEE_HEADERS, "紧急购电量（kWh）", "相对仅0:00节省（元）"))
        baseline = None
        for hours in strategies:
            label = "+".join(f"{hour}:00" for hour in (0, *hours))
            print(f"比较策略 {label}", flush=True)
            results = main_results if hours == UPDATE_HOURS else run_backtest(
                data, forecasts, update_hours=hours, dispatch_step=dispatch_step, verbose=False,
            )
            total = sum(row.total_fee for row in results)
            if baseline is None:
                baseline = total
            csv.writerow((label, sum(row.plan_fee for row in results),
                          sum(row.adjustment_fee for row in results),
                          sum(row.emergency_fee for row in results), total,
                          sum(row.metered.emergency.sum() for row in results) * DT, baseline - total))
    print(f"策略比较已保存至 {path}")
