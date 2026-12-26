"""问题2：固定电价下的三日随机滚动购电。"""

from microgrid.backtest import run_backtest
from microgrid.data import build_forecasts, load_year
from microgrid.reports import write_annual_result


def main():
    data = load_year()
    forecasts = build_forecasts(data)
    results = run_backtest(data, forecasts)
    write_annual_result("result2", data, forecasts, results)


if __name__ == "__main__":
    main()
