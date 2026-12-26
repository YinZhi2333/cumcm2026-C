"""问题1：固定日负载和光伏预测下的日循环购电。"""

from microgrid.data import read_fixed_day
from microgrid.optimization import solve_daily_cycle
from microgrid.reports import write_daily_result


def main():
    price, load, pv = read_fixed_day()
    schedule = solve_daily_cycle(price, load, pv)
    write_daily_result(schedule, price)


if __name__ == "__main__":
    main()
