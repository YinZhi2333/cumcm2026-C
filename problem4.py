"""问题4：将波动电价引入问题2和问题3的模型。"""

from microgrid.backtest import january_warmup, run_backtest
from microgrid.data import UPDATE_HOURS, build_forecasts, load_year
from microgrid.reports import compare_updates_requested, write_annual_result, write_strategy_comparison


def main(compare_updates=False):
    data = load_year(variable_price=True, published_pv=True)
    forecasts = build_forecasts(data)

    day_ahead = run_backtest(data, forecasts, initial_soc=january_warmup(data))
    write_annual_result("result4-2", data, forecasts, day_ahead)

    intraday = run_backtest(data, forecasts, update_hours=UPDATE_HOURS, dispatch_step=1)
    write_annual_result("result4-3", data, forecasts, intraday)
    if compare_updates:
        write_strategy_comparison("result4-3", data, forecasts, intraday, dispatch_step=1)


if __name__ == "__main__":
    main(compare_updates_requested())
