"""读取赛题附件，并按论文口径构造预测及联合场景。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SLOTS_PER_HOUR = 6
SLOTS = 24 * SLOTS_PER_HOUR
DT = 1 / SLOTS_PER_HOUR
UPDATE_HOURS = (6, 12, 18)
SCENARIOS = 20
RESIDUAL_DAYS = 60
WINDOW_DAYS = 3
SEED = 2026
PRICE_FLOOR = 1e-4


@dataclass
class YearData:
    """按日期对齐的全年实测数据和可选的光伏预报。

    主要字段
        dates、weekday 分别是日期和对应的星期编号，周一为 0。
        load、pv 是每天 144 个实测功率值（kW）。
        price 是单日固定电价或全年逐日波动电价（元/kWh）。
        pv_bulletins 存放每天 0、6、12、18 时发布的光伏预报（kW）。
    """

    dates: pd.DatetimeIndex
    weekday: np.ndarray
    load: np.ndarray
    pv: np.ndarray
    price: np.ndarray  # 固定电价 (144,) 或波动电价 (365, 144)
    pv_bulletins: np.ndarray | None  # 日期 × 发布批次 × 未来 144 个时段


@dataclass
class Forecasts:
    """联合场景使用的负载、光伏和电价点预测。

    主要字段
        load、pv_mean 分别是 LightGBM 负载预测和过去 7 天的光伏均值。
        price 是每日 0:00 得到的电价预测，固定电价时为 None。
        next_price[d, h] 是第 d 天 h 时利用当时可见的信息预测的次日电价。
    """

    load: np.ndarray
    pv_mean: np.ndarray
    price: np.ndarray | None
    next_price: np.ndarray | None  # 日期 × 起报小时 × 次日时段


@dataclass
class Scenarios:
    """送入随机规划的场景集合。

    主要字段
        load、pv 的行表示场景，列表示窗口内的 10 分钟时段，单位为 kW。
        price 的单位为元/kWh，固定电价时各场景共用一维曲线。
        price_point 是波动电价下日内时刻的 24 小时点预测，用于评估预测误差。
    """

    load: np.ndarray
    pv: np.ndarray
    price: np.ndarray
    price_point: np.ndarray | None = None


def read_fixed_day():
    """读取附件 1，依次返回 144 个时段的电价、负载和光伏预测功率。

    电价单位为元/kWh，负载和光伏单位为 kW。
    """

    table = pd.read_excel(DATA_DIR / "附件1.xlsx")
    values = table[["电价", "小区负载", "光伏发电预测功率"]].to_numpy(dtype=float)
    if values.shape != (SLOTS, 3) or not np.isfinite(values).all():
        raise ValueError("附件1须提供完整的144个10分钟时段")
    return tuple(values.T)


def read_daily_table(file, sheet=0):
    """把首列日期和其余 144 列时段值读成日期索引及二维数组。

    参数
        file 是 data/ 下的 Excel 文件名。
        sheet 是工作表名称或从 0 开始的序号。
    """

    table = pd.read_excel(DATA_DIR / file, sheet_name=sheet)
    dates = table.iloc[:, 0]
    if pd.api.types.is_numeric_dtype(dates):
        dates = pd.to_datetime(dates, unit="D", origin="1899-12-30")
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    values = table.iloc[:, 1:].to_numpy(dtype=float)
    if values.shape != (len(dates), SLOTS) or not np.isfinite(values).all():
        raise ValueError(f"{file} 工作表 {sheet} 的10分钟数据不完整")
    return dates, values


def read_pv_bulletins(dates, actual_pv):
    """以发布时刻的实测光伏为起点，将附件 3 的整点预报插值到 10 分钟。

    参数
        dates 是与附件 2 对齐的日期索引。
        actual_pv 是按日期和时段排列的实测光伏功率（kW）。

    返回形状为（天数，4 个发布批次，144 个时段）的光伏功率数组（kW）。
    """

    table = pd.read_excel(DATA_DIR / "附件3.xlsx")
    bulletin_dates = pd.to_datetime(table["日期"].ffill()).dt.normalize()
    hours = table["预报时刻"].astype(str).str.split(":").str[0].astype(int)
    expected = pd.MultiIndex.from_product([dates, (0, *UPDATE_HOURS)])
    table.index = pd.MultiIndex.from_arrays([bulletin_dates, hours])
    hourly = table.reindex(expected)[[f"预报{h}小时" for h in range(1, 25)]]
    if not np.isfinite(hourly.to_numpy(dtype=float)).all():
        raise ValueError("附件3缺少完整的逐小时光伏预报")

    bulletins = np.empty((len(dates), 4, SLOTS))
    slot_hours = np.arange(1, SLOTS + 1) / SLOTS_PER_HOUR
    for (date, hour), point in zip(expected, hourly.to_numpy(dtype=float)):
        day = dates.get_loc(date)
        anchor_slot = day * SLOTS + hour * SLOTS_PER_HOUR - 1
        anchor = actual_pv.flat[anchor_slot] if anchor_slot >= 0 else 0.0
        curve = np.interp(slot_hours, np.arange(25), np.r_[anchor, point])
        bulletins[day, hour // 6] = np.maximum(curve, 0)
    return bulletins


def load_year(*, variable_price=False, published_pv=False):
    """读取全年实际负载和光伏，并按题目需要载入电价与发布预报。

    参数
        variable_price 为 True 时读取附件 4 的逐日波动电价，否则用附件 1 的固定电价。
        published_pv 为 True 时读取并插值附件 3 的 24 小时光伏预报。
    """

    dates, load = read_daily_table("附件2.xlsx", "小区负载")
    pv_dates, pv = read_daily_table("附件2.xlsx", "光伏发电实际功率")
    if not dates.equals(pv_dates) or not dates.equals(pd.date_range("2025-01-01", "2025-12-31")):
        raise ValueError("附件2的负载与光伏须按同一顺序覆盖2025年每日")
    if variable_price:
        price_dates, price = read_daily_table("附件4.xlsx")
        if not dates.equals(price_dates):
            raise ValueError("附件4的电价日期与附件2不一致")
    else:
        price, _, _ = read_fixed_day()
    bulletins = read_pv_bulletins(dates, pv) if published_pv else None
    return YearData(dates, dates.dayofweek.to_numpy(), load, pv, price, bulletins)


def forecast_features(date, history, *, price_model):
    """为目标日的 144 个时段生成日历、历史同期值和滚动统计特征。

    参数
        date 是要预测的日期。
        history 每行是此前一天的 144 个时段值，按日期从早到晚排列。
        price_model 为 True 时加入电价模型使用的 14、21、28 天滞后特征。
    """

    slots = np.arange(SLOTS, dtype=np.float32)
    calendar = (slots, (slots + 1) / SLOTS_PER_HOUR, date.dayofweek,
                date.dayofweek >= 5, date.month, date.dayofyear)
    lag_days = (1, 2, 7, 14, 21, 28) if price_model else (1, 2, 7)
    lags = [history[-lag] if len(history) >= lag else np.full(SLOTS, np.nan)
            for lag in lag_days]
    differences = [lags[0] - (lags[1] if len(history) >= 2 else lags[0])]
    if price_model:
        differences.append(lags[2] - lags[3])
    statistics = [stat for days in (7, 28)
                  for stat in (history[-days:].mean(axis=0), history[-days:].std(axis=0))]
    columns = (*calendar, *lags, *differences, *statistics)
    return np.column_stack([np.broadcast_to(col, SLOTS) for col in columns]).astype(np.float32)


def rolling_lightgbm(dates, actual, *, price_model=False, intraday=False):
    """每天用此前的数据重新训练 LightGBM，预测当日各时段。

    参数
        dates 是与实际值对应的日期索引。
        actual 是形状为（天数，144）的实测负载（kW）或电价（元/kWh）。
        price_model 控制是否使用电价模型的特征、参数和初期基线。
        intraday 为 True 时，也在各日内整点用当时已知的信息预测次日电价。

    返回日初预测和可选的次日电价数组。有历史但训练样本较少时采用简单历史基线。
    """

    from lightgbm import LGBMRegressor

    features = np.stack([forecast_features(dates[d], actual[:d], price_model=price_model)
                         for d in range(7, len(dates))])
    target = actual.astype(np.float32)
    predicted = np.full(actual.shape, np.nan)
    next_price = np.full((len(dates), 24, SLOTS), np.nan, dtype=np.float32) if intraday else None
    floor = PRICE_FLOOR if price_model else 0.0
    model = LGBMRegressor(
        objective="regression", n_estimators=180 if price_model else 220,
        learning_rate=0.05, num_leaves=31, min_child_samples=24 if price_model else 30,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        random_state=SEED + (17 if price_model else 0), n_jobs=-1, verbosity=-1,
    )
    for day in range(1, len(dates)):
        if day < 15:
            predicted[day] = (target[day - 7] if price_model and day >= 7
                              else target[max(0, day - 7):day].mean(axis=0))
            continue

        training = features[:day - 7]
        model.fit(training.reshape(-1, features.shape[-1]), target[7:day].ravel())
        predicted[day] = np.maximum(model.predict(features[day - 7]), floor)
        if intraday:
            # 次日电价用同一模型，前一日特征由已观测前缀和预测后缀拼成。
            history = np.vstack((actual[max(0, day - 27):day], predicted[day]))
            tomorrow = dates[day] + pd.Timedelta(days=1)
            for hour in range(1, 24):
                start = hour * SLOTS_PER_HOUR
                history[-1, :start] = actual[day, :start]
                features_next = forecast_features(tomorrow, history, price_model=True)
                next_price[day, hour] = np.maximum(model.predict(features_next), floor)
    return predicted, next_price


def build_forecasts(data):
    """根据全年数据生成负载预测、光伏历史均值和所需的电价预测。

    参数 data 是 load_year 返回的 YearData，电价类型和光伏预报决定预测范围。
    """

    load, _ = rolling_lightgbm(data.dates, data.load)
    pv_mean = np.full(data.pv.shape, np.nan)
    for day in range(1, len(data.dates)):
        pv_mean[day] = data.pv[max(0, day - 7):day].mean(axis=0)
    price, next_price = None, None
    if data.price.ndim == 2:
        price, next_price = rolling_lightgbm(
            data.dates, data.price, price_model=True, intraday=data.pv_bulletins is not None,
        )
    return Forecasts(load, pv_mean, price, next_price)


def sample_days(day, candidates, *, hour=0, salt=0):
    """有放回地抽取历史日，返回随机数生成器与抽中的日期下标。

    参数
        day、hour 是当前决策日的下标和小时，用于固定随机种子。
        candidates 是可抽取的历史日期下标。
        salt 是区分题目抽样序列的种子偏移。
    """

    rng = np.random.default_rng(SEED + 10007 * day + 101 * hour + salt)
    return rng, rng.choice(candidates, size=SCENARIOS, replace=True)


def day_ahead_scenarios(data, forecasts, day, *, published_pv):
    """构造日初最多三天的联合场景。

    第一天在点预测上叠加同一历史日的预测误差，后续日抽取同星期的实测曲线。

    参数
        data、forecasts 分别提供实测数据和点预测。
        day 是当前决策日在全年数据中的下标。
        published_pv 选择附件 3 的 0:00 光伏预报或过去 7 天的光伏均值。
    """

    pv_prediction = data.pv_bulletins[:, 0] if published_pv else forecasts.pv_mean
    variable = forecasts.price is not None
    first_history_day = 7 if variable and published_pv else 1
    history = np.arange(max(first_history_day, day - RESIDUAL_DAYS), day)
    salt = 404 if variable and not published_pv else 0
    rng, selected = sample_days(day, history, salt=salt)

    series = [(data.load, forecasts.load, 0.0), (data.pv, pv_prediction, 0.0)]
    if variable:
        series.append((data.price, forecasts.price, PRICE_FLOOR))
    blocks = [[np.maximum(prediction[day] + (actual[selected] - prediction[selected]), floor)]
              for actual, prediction, floor in series]

    # 后续日按同星期历史日成组抽样，保留负载、光伏和电价的相关性。
    window = min(WINDOW_DAYS, len(data.dates) - day)
    candidates = history if variable and published_pv else np.arange(day)
    for tomorrow in range(day + 1, day + window):
        matching = candidates[data.weekday[candidates] == data.weekday[tomorrow]]
        picked = rng.choice(matching if len(matching) else history, size=SCENARIOS, replace=True)
        for block, (actual, _, floor) in zip(blocks, series):
            block.append(np.maximum(actual[picked], floor) if floor else actual[picked])

    load, pv, *prices = [np.concatenate(block, axis=1) for block in blocks]
    return Scenarios(load, pv, prices[0] if variable else np.tile(data.price, window))


def intraday_point(data, forecasts, day, hour):
    """用当前整点已知的信息预测接下来 24 小时，窗口跨到次日同一时刻。

    参数
        data 提供实测曲线和各时刻发布的光伏预报。
        forecasts 提供日初负载预测和波动电价下的日初、次日电价预测。
        day 是日期下标，hour 是当日决策整点（1 至 23）。

    返回 144 个时段的负载和光伏点预测，波动电价下还返回电价点预测。
    """

    start = hour * SLOTS_PER_HOUR
    observed = slice(start - SLOTS_PER_HOUR, start)
    load_bias = (data.load[day, observed] - forecasts.load[day, observed]).mean()
    history = np.arange(max(0, day - RESIDUAL_DAYS), day)
    matching = history[data.weekday[history] == (data.weekday[day] + 1) % 7]
    candidates = matching if len(matching) else history[-7:]
    next_load = data.load[candidates, :start].mean(axis=0)
    load = np.maximum(np.r_[forecasts.load[day, start:], next_load] + load_bias, 0.0)

    batch = hour // 6
    shift = (hour % 6) * SLOTS_PER_HOUR
    pv = data.pv_bulletins[day, batch, shift:].copy()
    if shift:
        tail_slots = (start + np.arange(len(pv), SLOTS)) % SLOTS
        pv = np.r_[pv, data.pv[max(0, day - 7):day, tail_slots].mean(axis=0)]
    if forecasts.price is None:
        return load, pv

    pv[:SLOTS_PER_HOUR] = np.linspace(data.pv[day, start - 1], pv[SLOTS_PER_HOUR - 1],
                                     SLOTS_PER_HOUR + 1)[1:]
    price_bias = (data.price[day, observed] - forecasts.price[day, observed]).mean()
    price = np.r_[forecasts.price[day, start:] + price_bias,
                  forecasts.next_price[day, hour, :start]]
    return load, np.maximum(pv, 0.0), np.maximum(price, PRICE_FLOOR)


def intraday_scenarios(data, forecasts, day, hour):
    """把历史同一决策小时的 24 小时预测误差加到当前点预测上，形成联合场景。

    参数
        data、forecasts 用于算出历史预测误差和当前点预测。
        day、hour 是当前日期下标和决策小时，窗口截止于次日同一时刻。

    每个场景的负载、光伏和波动电价都使用同一天起始的历史误差块。
    """

    variable = forecasts.price is not None
    history = np.arange(max(15 if variable else 7, day - RESIDUAL_DAYS), day)
    _, sampled = sample_days(day, history, hour=hour)
    point = intraday_point(data, forecasts, day, hour)
    past_points = np.asarray([intraday_point(data, forecasts, j, hour) for j in sampled])
    start = hour * SLOTS_PER_HOUR
    scenarios = []
    for col, actual in enumerate((data.load, data.pv, data.price) if variable else (data.load, data.pv)):
        measured = np.concatenate((actual[sampled, start:], actual[sampled + 1, :start]), axis=1)
        floor = PRICE_FLOOR if col == 2 else 0.0
        scenarios.append(np.maximum(point[col] + (measured - past_points[:, col]), floor))
    load, pv, *prices = scenarios
    return Scenarios(load, pv, prices[0] if variable else np.roll(data.price, -start),
                     point[2] if variable else None)
