"""问题3：固定电价下用新一批光伏预报滚动调整购电。"""

from microgrid.backtest import run_backtest
from microgrid.data import UPDATE_HOURS, build_forecasts, load_year
from microgrid.reports import compare_updates_requested, write_annual_result, write_strategy_comparison


def main(compare_updates=False):
    data = load_year(published_pv=True)
    forecasts = build_forecasts(data)
    results = run_backtest(data, forecasts, update_hours=UPDATE_HOURS)
    write_annual_result("result3", data, forecasts, results)
    if compare_updates:
        write_strategy_comparison("result3", data, forecasts, results)


if __name__ == "__main__":
    main(compare_updates_requested())
