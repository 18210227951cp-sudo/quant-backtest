from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
import pandas as pd

StrategyType = Literal[
    "ma",
    "rsi",
    "macd",
    "breakout",
    "bollinger",
    "volume_divergence",
    "pe_roe",
    "news_sentiment",
    "pair_trading",
    "macro_factor",
]


@dataclass
class _Position:
    cash: float
    shares: int


SignalFunc = Callable[[pd.DataFrame, int], tuple[bool, bool]]
StateFunc = Callable[[pd.DataFrame, int, int], int]


def _to_date_str(dt: pd.Timestamp) -> str:
    return pd.to_datetime(dt).strftime("%Y-%m-%d")


def _max_drawdown(values: list[float]) -> float:
    if not values:
        return 0.0
    arr = np.array(values, dtype=float)
    peak = np.maximum.accumulate(arr)
    dd = arr / peak - 1.0
    return float(dd.min() * 100.0)


def _sharpe_ratio(values: list[float], risk_free_rate: float = 0.025) -> float:
    if len(values) < 3:
        return 0.0
    v = np.array(values, dtype=float)
    r = v[1:] / v[:-1] - 1.0
    rf_daily = (1.0 + risk_free_rate) ** (1.0 / 252.0) - 1.0
    excess = r - rf_daily
    std = float(np.std(excess, ddof=1))
    if std == 0.0 or math.isnan(std):
        return 0.0
    return float(np.sqrt(252.0) * float(np.mean(excess)) / std)


def _validate_base_data(df: pd.DataFrame, initial_capital: float) -> pd.DataFrame:
    if initial_capital <= 0:
        raise ValueError("参数错误：初始资金必须为正数。")
    if df is None or df.empty:
        raise ValueError("数据为空，无法回测。")

    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"数据格式错误：缺少必要列 {missing}。")

    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date").reset_index(drop=True)
    return data


def _finalize_result(
    data: pd.DataFrame,
    trades: list[dict[str, Any]],
    portfolio_values: list[float],
    benchmark_values: list[float],
    initial_capital: float,
) -> dict[str, Any]:
    final_value = float(portfolio_values[-1])
    total_return = (final_value / float(initial_capital) - 1.0) * 100.0

    start_date = pd.to_datetime(data.loc[0, "Date"])
    end_date = pd.to_datetime(data.loc[len(data) - 1, "Date"])
    days = (end_date - start_date).days
    if days <= 0:
        annual_return = 0.0
    else:
        annual_return = ((final_value / float(initial_capital)) ** (365.0 / float(days)) - 1.0) * 100.0

    mdd = _max_drawdown([float(v) for v in portfolio_values])
    sharpe = _sharpe_ratio([float(v) for v in portfolio_values], risk_free_rate=0.025)

    wins = 0
    pairs = 0
    pending_buy: dict[str, Any] | None = None
    for t in trades:
        if t["action"] == "BUY":
            pending_buy = t
        elif t["action"] == "SELL" and pending_buy is not None:
            pairs += 1
            pnl = (float(t["price"]) - float(pending_buy["price"])) * float(t["shares"])
            if pnl > 0:
                wins += 1
            pending_buy = None

    win_rate = (wins / pairs * 100.0) if pairs > 0 else 0.0

    stats = {
        "total_return": round(float(total_return), 2),
        "annual_return": round(float(annual_return), 2),
        "max_drawdown": round(float(mdd), 2),
        "sharpe_ratio": round(float(sharpe), 2),
        "win_rate": round(float(win_rate), 1),
        "total_trades": int(len(trades)),
    }

    return {
        "dates": [_to_date_str(v) for v in data["Date"].tolist()],
        "portfolio_values": portfolio_values,
        "benchmark_values": benchmark_values,
        "trades": trades,
        "stats": stats,
    }


def _run_signal_strategy(df: pd.DataFrame, initial_capital: float, signal_func: SignalFunc) -> dict[str, Any]:
    data = _validate_base_data(df, initial_capital)
    if len(data) < 3:
        raise ValueError("数据长度不足，至少需要 3 条记录才能回测。")

    pos = _Position(cash=float(initial_capital), shares=0)
    trades: list[dict[str, Any]] = []
    portfolio_values: list[float] = []

    first_close = float(data.loc[0, "Close"])
    benchmark_shares = float(initial_capital) / first_close if first_close > 0 else 0.0
    benchmark_values: list[float] = []

    for i in range(len(data)):
        row = data.loc[i]
        price = float(row["Close"])
        dt = row["Date"]

        if i > 0:
            buy_signal, sell_signal = signal_func(data, i)

            if buy_signal and pos.shares == 0:
                buy_cash = pos.cash * 0.9
                buy_shares = int(buy_cash // price) if price > 0 else 0
                if buy_shares > 0:
                    cost = buy_shares * price
                    pos.cash -= cost
                    pos.shares += buy_shares
                    trades.append(
                        {
                            "date": _to_date_str(dt),
                            "action": "BUY",
                            "price": round(price, 4),
                            "shares": buy_shares,
                            "value": round(cost, 2),
                        }
                    )
            elif sell_signal and pos.shares > 0:
                proceeds = pos.shares * price
                sell_shares = pos.shares
                pos.cash += proceeds
                pos.shares = 0
                trades.append(
                    {
                        "date": _to_date_str(dt),
                        "action": "SELL",
                        "price": round(price, 4),
                        "shares": sell_shares,
                        "value": round(proceeds, 2),
                    }
                )

        portfolio_values.append(round(pos.cash + pos.shares * price, 2))
        benchmark_values.append(round(benchmark_shares * price, 2))

    return _finalize_result(data, trades, portfolio_values, benchmark_values, initial_capital)


def _run_state_strategy(df: pd.DataFrame, initial_capital: float, state_func: StateFunc) -> dict[str, Any]:
    data = _validate_base_data(df, initial_capital)
    if len(data) < 3:
        raise ValueError("数据长度不足，至少需要 3 条记录才能回测。")

    pos = _Position(cash=float(initial_capital), shares=0)
    trades: list[dict[str, Any]] = []
    portfolio_values: list[float] = []

    first_close = float(data.loc[0, "Close"])
    benchmark_shares = float(initial_capital) / first_close if first_close > 0 else 0.0
    benchmark_values: list[float] = []

    def _current_state(shares: int) -> int:
        if shares > 0:
            return 1
        if shares < 0:
            return -1
        return 0

    for i in range(len(data)):
        row = data.loc[i]
        price = float(row["Close"])
        dt = row["Date"]

        if i > 0:
            current_state = _current_state(pos.shares)
            desired_state = int(state_func(data, i, current_state))
            if desired_state not in {-1, 0, 1}:
                raise ValueError("策略状态函数返回值必须是 -1/0/1。")

            if desired_state != current_state:
                if pos.shares > 0:
                    proceeds = pos.shares * price
                    sell_shares = pos.shares
                    pos.cash += proceeds
                    pos.shares = 0
                    trades.append(
                        {
                            "date": _to_date_str(dt),
                            "action": "SELL",
                            "price": round(price, 4),
                            "shares": sell_shares,
                            "value": round(proceeds, 2),
                        }
                    )
                elif pos.shares < 0:
                    cover_shares = int(abs(pos.shares))
                    cover_cost = cover_shares * price
                    pos.cash -= cover_cost
                    pos.shares = 0
                    trades.append(
                        {
                            "date": _to_date_str(dt),
                            "action": "COVER",
                            "price": round(price, 4),
                            "shares": cover_shares,
                            "value": round(cover_cost, 2),
                        }
                    )

                if desired_state == 1:
                    buy_cash = pos.cash * 0.9
                    buy_shares = int(buy_cash // price) if price > 0 else 0
                    if buy_shares > 0:
                        cost = buy_shares * price
                        pos.cash -= cost
                        pos.shares += buy_shares
                        trades.append(
                            {
                                "date": _to_date_str(dt),
                                "action": "BUY",
                                "price": round(price, 4),
                                "shares": buy_shares,
                                "value": round(cost, 2),
                            }
                        )
                elif desired_state == -1:
                    short_value = pos.cash * 0.9
                    short_shares = int(short_value // price) if price > 0 else 0
                    if short_shares > 0:
                        proceeds = short_shares * price
                        pos.cash += proceeds
                        pos.shares -= short_shares
                        trades.append(
                            {
                                "date": _to_date_str(dt),
                                "action": "SHORT",
                                "price": round(price, 4),
                                "shares": short_shares,
                                "value": round(proceeds, 2),
                            }
                        )

        portfolio_values.append(round(pos.cash + pos.shares * price, 2))
        benchmark_values.append(round(benchmark_shares * price, 2))

    return _finalize_result(data, trades, portfolio_values, benchmark_values, initial_capital)


def run_double_ma_strategy(
    df: pd.DataFrame, short_window: int, long_window: int, initial_capital: float
) -> dict[str, Any]:
    if short_window >= long_window:
        raise ValueError("参数错误：短期均线周期必须小于长期均线周期。")

    data = _validate_base_data(df, initial_capital)
    if len(data) < long_window + 2:
        raise ValueError("数据长度不足：日期范围太短，无法计算长期均线。请扩大日期范围后重试。")

    data["ma_short"] = data["Close"].rolling(window=int(short_window), min_periods=int(short_window)).mean()
    data["ma_long"] = data["Close"].rolling(window=int(long_window), min_periods=int(long_window)).mean()

    def _signals(frame: pd.DataFrame, i: int) -> tuple[bool, bool]:
        prev = frame.loc[i - 1]
        curr = frame.loc[i]
        s0, l0 = prev["ma_short"], prev["ma_long"]
        s1, l1 = curr["ma_short"], curr["ma_long"]
        can_signal = pd.notna(s0) and pd.notna(l0) and pd.notna(s1) and pd.notna(l1)
        if not can_signal:
            return False, False
        golden_cross = float(s0) <= float(l0) and float(s1) > float(l1)
        death_cross = float(s0) >= float(l0) and float(s1) < float(l1)
        return golden_cross, death_cross

    return _run_signal_strategy(data, initial_capital, _signals)


def run_rsi_strategy(
    df: pd.DataFrame,
    rsi_period: int,
    oversold: float,
    overbought: float,
    initial_capital: float,
) -> dict[str, Any]:
    if rsi_period < 2 or rsi_period > 60:
        raise ValueError("参数错误：RSI 周期需在 2 到 60 之间。")
    if oversold >= overbought:
        raise ValueError("参数错误：超卖阈值必须小于超买阈值。")
    if oversold <= 0 or overbought >= 100:
        raise ValueError("参数错误：RSI 阈值应在 0 到 100 之间。")

    data = _validate_base_data(df, initial_capital)
    if len(data) < rsi_period + 3:
        raise ValueError("数据长度不足：无法计算 RSI，请扩大日期范围后重试。")

    delta = data["Close"].diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=rsi_period, min_periods=rsi_period).mean()
    avg_loss = loss.rolling(window=rsi_period, min_periods=rsi_period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    data["rsi"] = 100.0 - (100.0 / (1.0 + rs))
    data["rsi"] = data["rsi"].fillna(100.0)

    def _signals(frame: pd.DataFrame, i: int) -> tuple[bool, bool]:
        prev_rsi = frame.loc[i - 1, "rsi"]
        curr_rsi = frame.loc[i, "rsi"]
        if pd.isna(prev_rsi) or pd.isna(curr_rsi):
            return False, False
        buy_signal = float(prev_rsi) <= float(oversold) and float(curr_rsi) > float(oversold)
        sell_signal = float(prev_rsi) >= float(overbought) and float(curr_rsi) < float(overbought)
        return buy_signal, sell_signal

    return _run_signal_strategy(data, initial_capital, _signals)


def run_macd_strategy(
    df: pd.DataFrame,
    fast_period: int,
    slow_period: int,
    signal_period: int,
    initial_capital: float,
) -> dict[str, Any]:
    if fast_period >= slow_period:
        raise ValueError("参数错误：MACD 快线周期必须小于慢线周期。")
    if min(fast_period, slow_period, signal_period) < 2:
        raise ValueError("参数错误：MACD 周期必须大于等于 2。")

    data = _validate_base_data(df, initial_capital)
    min_required = slow_period + signal_period + 2
    if len(data) < min_required:
        raise ValueError("数据长度不足：无法计算 MACD，请扩大日期范围后重试。")

    ema_fast = data["Close"].ewm(span=fast_period, adjust=False).mean()
    ema_slow = data["Close"].ewm(span=slow_period, adjust=False).mean()
    data["macd"] = ema_fast - ema_slow
    data["macd_signal"] = data["macd"].ewm(span=signal_period, adjust=False).mean()

    def _signals(frame: pd.DataFrame, i: int) -> tuple[bool, bool]:
        prev_macd = frame.loc[i - 1, "macd"]
        prev_signal = frame.loc[i - 1, "macd_signal"]
        curr_macd = frame.loc[i, "macd"]
        curr_signal = frame.loc[i, "macd_signal"]
        buy_signal = float(prev_macd) <= float(prev_signal) and float(curr_macd) > float(curr_signal)
        sell_signal = float(prev_macd) >= float(prev_signal) and float(curr_macd) < float(curr_signal)
        return buy_signal, sell_signal

    return _run_signal_strategy(data, initial_capital, _signals)


def run_breakout_strategy(
    df: pd.DataFrame,
    breakout_window: int,
    stop_window: int,
    initial_capital: float,
) -> dict[str, Any]:
    if breakout_window < 5 or breakout_window > 250:
        raise ValueError("参数错误：突破周期建议在 5 到 250 之间。")
    if stop_window < 2 or stop_window > 250:
        raise ValueError("参数错误：止损周期建议在 2 到 250 之间。")

    data = _validate_base_data(df, initial_capital)
    min_required = max(breakout_window, stop_window) + 2
    if len(data) < min_required:
        raise ValueError("数据长度不足：无法计算突破策略，请扩大日期范围后重试。")

    data["breakout_high"] = data["High"].rolling(window=breakout_window, min_periods=breakout_window).max().shift(1)
    data["stop_low"] = data["Low"].rolling(window=stop_window, min_periods=stop_window).min().shift(1)

    def _signals(frame: pd.DataFrame, i: int) -> tuple[bool, bool]:
        close_price = float(frame.loc[i, "Close"])
        breakout_high = frame.loc[i, "breakout_high"]
        stop_low = frame.loc[i, "stop_low"]
        if pd.isna(breakout_high) or pd.isna(stop_low):
            return False, False
        buy_signal = close_price > float(breakout_high)
        sell_signal = close_price < float(stop_low)
        return buy_signal, sell_signal

    return _run_signal_strategy(data, initial_capital, _signals)


def run_bollinger_strategy(
    df: pd.DataFrame,
    bollinger_window: int,
    bollinger_std_mult: float,
    initial_capital: float,
) -> dict[str, Any]:
    if bollinger_window < 5 or bollinger_window > 250:
        raise ValueError("参数错误：布林带周期建议在 5 到 250 之间。")
    if bollinger_std_mult <= 0.1 or bollinger_std_mult > 5.0:
        raise ValueError("参数错误：布林带标准差倍数建议在 0.1 到 5.0 之间。")

    data = _validate_base_data(df, initial_capital)
    min_required = bollinger_window + 2
    if len(data) < min_required:
        raise ValueError("数据长度不足：无法计算布林带策略，请扩大日期范围后重试。")

    data["bb_mid"] = data["Close"].rolling(window=bollinger_window, min_periods=bollinger_window).mean()
    rolling_std = data["Close"].rolling(window=bollinger_window, min_periods=bollinger_window).std(ddof=0)
    data["bb_upper"] = data["bb_mid"] + float(bollinger_std_mult) * rolling_std
    data["bb_lower"] = data["bb_mid"] - float(bollinger_std_mult) * rolling_std

    def _signals(frame: pd.DataFrame, i: int) -> tuple[bool, bool]:
        prev_close = frame.loc[i - 1, "Close"]
        curr_close = frame.loc[i, "Close"]
        prev_upper = frame.loc[i - 1, "bb_upper"]
        curr_upper = frame.loc[i, "bb_upper"]
        prev_lower = frame.loc[i - 1, "bb_lower"]
        curr_lower = frame.loc[i, "bb_lower"]
        has_nan = (
            pd.isna(prev_close)
            or pd.isna(curr_close)
            or pd.isna(prev_upper)
            or pd.isna(curr_upper)
            or pd.isna(prev_lower)
            or pd.isna(curr_lower)
        )
        if has_nan:
            return False, False

        buy_signal = float(prev_close) <= float(prev_upper) and float(curr_close) > float(curr_upper)
        sell_signal = float(prev_close) >= float(prev_lower) and float(curr_close) < float(curr_lower)
        return buy_signal, sell_signal

    return _run_signal_strategy(data, initial_capital, _signals)


def run_volume_divergence_strategy(
    df: pd.DataFrame,
    divergence_window: int,
    min_price_change: float,
    min_volume_change: float,
    initial_capital: float,
) -> dict[str, Any]:
    if divergence_window < 2 or divergence_window > 120:
        raise ValueError("参数错误：量价背离观察周期建议在 2 到 120 之间。")
    if min_price_change <= 0 or min_price_change >= 0.5:
        raise ValueError("参数错误：最小价格变化阈值需在 0 到 0.5 之间。")
    if min_volume_change <= 0 or min_volume_change >= 3.0:
        raise ValueError("参数错误：最小成交量变化阈值需在 0 到 3.0 之间。")

    data = _validate_base_data(df, initial_capital)
    min_required = divergence_window + 2
    if len(data) < min_required:
        raise ValueError("数据长度不足：无法计算量价背离策略，请扩大日期范围后重试。")

    data["price_change_n"] = data["Close"] / data["Close"].shift(divergence_window) - 1.0
    data["volume_change_n"] = data["Volume"] / data["Volume"].shift(divergence_window) - 1.0

    def _signals(frame: pd.DataFrame, i: int) -> tuple[bool, bool]:
        price_chg = frame.loc[i, "price_change_n"]
        vol_chg = frame.loc[i, "volume_change_n"]
        if pd.isna(price_chg) or pd.isna(vol_chg):
            return False, False

        buy_signal = float(price_chg) <= -float(min_price_change) and float(vol_chg) >= float(min_volume_change)
        sell_signal = float(price_chg) >= float(min_price_change) and float(vol_chg) <= -float(min_volume_change)
        return buy_signal, sell_signal

    return _run_signal_strategy(data, initial_capital, _signals)


def run_pe_roe_strategy(
    df: pd.DataFrame,
    pe_value: float,
    roe_value: float,
    pe_threshold: float,
    roe_threshold: float,
    initial_capital: float,
) -> dict[str, Any]:
    if pe_value <= 0:
        raise ValueError("参数错误：PE 必须为正数。")
    if pe_threshold <= 0:
        raise ValueError("参数错误：PE 阈值必须为正数。")
    if roe_threshold <= -1.0 or roe_threshold >= 5.0:
        raise ValueError("参数错误：ROE 阈值应在 -1.0 到 5.0 之间。")

    data = _validate_base_data(df, initial_capital)
    if len(data) < 3:
        raise ValueError("数据长度不足，至少需要 3 条记录才能回测。")

    selected = float(pe_value) <= float(pe_threshold) and float(roe_value) >= float(roe_threshold)

    def _signals(_frame: pd.DataFrame, i: int) -> tuple[bool, bool]:
        if not selected:
            return False, False
        # 通过基本面筛选后，仅在起始阶段建仓，后续持有。
        buy_signal = i == 1
        sell_signal = False
        return buy_signal, sell_signal

    return _run_signal_strategy(data, initial_capital, _signals)


def run_news_sentiment_strategy(
    df: pd.DataFrame,
    sentiment_scores: list[float],
    sentiment_positive_threshold: float,
    sentiment_negative_threshold: float,
    initial_capital: float,
) -> dict[str, Any]:
    if sentiment_positive_threshold <= sentiment_negative_threshold:
        raise ValueError("参数错误：情感正阈值必须大于负阈值。")

    data = _validate_base_data(df, initial_capital)
    if len(data) < 3:
        raise ValueError("数据长度不足，至少需要 3 条记录才能回测。")
    if not sentiment_scores:
        raise ValueError("参数错误：新闻情感策略需要输入 sentiment_scores。")
    if len(sentiment_scores) != len(data):
        raise ValueError("参数错误：sentiment_scores 长度必须与回测数据条数一致。")

    data["sentiment_score"] = pd.to_numeric(pd.Series(sentiment_scores), errors="coerce")
    if data["sentiment_score"].isna().any():
        raise ValueError("参数错误：sentiment_scores 中包含非数值项。")

    def _signals(frame: pd.DataFrame, i: int) -> tuple[bool, bool]:
        prev_score = frame.loc[i - 1, "sentiment_score"]
        curr_score = frame.loc[i, "sentiment_score"]
        buy_signal = (
            float(prev_score) <= float(sentiment_positive_threshold)
            and float(curr_score) > float(sentiment_positive_threshold)
        )
        sell_signal = (
            float(prev_score) >= float(sentiment_negative_threshold)
            and float(curr_score) < float(sentiment_negative_threshold)
        )
        return buy_signal, sell_signal

    return _run_signal_strategy(data, initial_capital, _signals)


def run_pair_trading_strategy(
    df: pd.DataFrame,
    pair_secondary_close_prices: list[float],
    pair_window: int,
    pair_entry_z: float,
    pair_exit_z: float,
    initial_capital: float,
) -> dict[str, Any]:
    if pair_window < 5 or pair_window > 250:
        raise ValueError("参数错误：配对交易窗口建议在 5 到 250 之间。")
    if pair_entry_z <= 0:
        raise ValueError("参数错误：开仓Z分数阈值必须为正数。")
    if pair_exit_z < 0 or pair_exit_z >= pair_entry_z:
        raise ValueError("参数错误：平仓Z分数阈值必须在 0 到开仓阈值之间。")

    data = _validate_base_data(df, initial_capital)
    if not pair_secondary_close_prices:
        raise ValueError("参数错误：配对交易需要输入 pair_secondary_close_prices。")
    if len(pair_secondary_close_prices) != len(data):
        raise ValueError("参数错误：pair_secondary_close_prices 长度必须与回测数据条数一致。")

    data["pair_secondary_close"] = pd.to_numeric(pd.Series(pair_secondary_close_prices), errors="coerce")
    if data["pair_secondary_close"].isna().any():
        raise ValueError("参数错误：pair_secondary_close_prices 中包含非数值项。")

    data["pair_spread"] = data["Close"] - data["pair_secondary_close"]
    spread_mean = data["pair_spread"].rolling(window=pair_window, min_periods=pair_window).mean()
    spread_std = data["pair_spread"].rolling(window=pair_window, min_periods=pair_window).std(ddof=0)
    data["pair_zscore"] = (data["pair_spread"] - spread_mean) / spread_std.replace(0.0, np.nan)

    def _state(frame: pd.DataFrame, i: int, current_state: int) -> int:
        z = frame.loc[i, "pair_zscore"]
        if pd.isna(z):
            return current_state
        z_val = float(z)
        if z_val >= float(pair_entry_z):
            return -1
        if z_val <= -float(pair_entry_z):
            return 1
        if abs(z_val) <= float(pair_exit_z):
            return 0
        return current_state

    return _run_state_strategy(data, initial_capital, _state)


def run_macro_factor_strategy(
    df: pd.DataFrame,
    macro_interest_rates: list[float],
    macro_exchange_rates: list[float],
    macro_signal_window: int,
    macro_long_threshold: float,
    macro_short_threshold: float,
    initial_capital: float,
) -> dict[str, Any]:
    if macro_signal_window < 2 or macro_signal_window > 120:
        raise ValueError("参数错误：宏观信号窗口建议在 2 到 120 之间。")
    if macro_long_threshold <= macro_short_threshold:
        raise ValueError("参数错误：做多阈值必须大于做空阈值。")

    data = _validate_base_data(df, initial_capital)
    if not macro_interest_rates or not macro_exchange_rates:
        raise ValueError("参数错误：宏观因子策略需要输入利率与汇率序列。")
    if len(macro_interest_rates) != len(data) or len(macro_exchange_rates) != len(data):
        raise ValueError("参数错误：宏观因子序列长度必须与回测数据条数一致。")

    data["macro_rate"] = pd.to_numeric(pd.Series(macro_interest_rates), errors="coerce")
    data["macro_fx"] = pd.to_numeric(pd.Series(macro_exchange_rates), errors="coerce")
    if data[["macro_rate", "macro_fx"]].isna().any().any():
        raise ValueError("参数错误：宏观因子序列中包含非数值项。")

    rate_change = data["macro_rate"].diff().fillna(0.0)
    fx_change = data["macro_fx"].diff().fillna(0.0)
    data["macro_raw_signal"] = -(rate_change + fx_change)
    data["macro_signal"] = data["macro_raw_signal"].rolling(
        window=macro_signal_window,
        min_periods=macro_signal_window,
    ).mean()

    def _state(frame: pd.DataFrame, i: int, _current_state: int) -> int:
        signal = frame.loc[i, "macro_signal"]
        if pd.isna(signal):
            return 0
        signal_val = float(signal)
        if signal_val >= float(macro_long_threshold):
            return 1
        if signal_val <= float(macro_short_threshold):
            return -1
        return 0

    return _run_state_strategy(data, initial_capital, _state)


def run_strategy(df: pd.DataFrame, strategy: StrategyType, initial_capital: float, **params: Any) -> dict[str, Any]:
    if strategy == "ma":
        return run_double_ma_strategy(
            df,
            short_window=int(params.get("short_window", 5)),
            long_window=int(params.get("long_window", 20)),
            initial_capital=initial_capital,
        )
    if strategy == "rsi":
        return run_rsi_strategy(
            df,
            rsi_period=int(params.get("rsi_period", 14)),
            oversold=float(params.get("oversold", 30)),
            overbought=float(params.get("overbought", 70)),
            initial_capital=initial_capital,
        )
    if strategy == "macd":
        return run_macd_strategy(
            df,
            fast_period=int(params.get("fast_period", 12)),
            slow_period=int(params.get("slow_period", 26)),
            signal_period=int(params.get("signal_period", 9)),
            initial_capital=initial_capital,
        )
    if strategy == "breakout":
        return run_breakout_strategy(
            df,
            breakout_window=int(params.get("breakout_window", 20)),
            stop_window=int(params.get("stop_window", 10)),
            initial_capital=initial_capital,
        )
    if strategy == "bollinger":
        return run_bollinger_strategy(
            df,
            bollinger_window=int(params.get("bollinger_window", 20)),
            bollinger_std_mult=float(params.get("bollinger_std_mult", 2.0)),
            initial_capital=initial_capital,
        )
    if strategy == "volume_divergence":
        return run_volume_divergence_strategy(
            df,
            divergence_window=int(params.get("divergence_window", 5)),
            min_price_change=float(params.get("min_price_change", 0.01)),
            min_volume_change=float(params.get("min_volume_change", 0.05)),
            initial_capital=initial_capital,
        )
    if strategy == "pe_roe":
        return run_pe_roe_strategy(
            df,
            pe_value=float(params.get("pe_value", 15.0)),
            roe_value=float(params.get("roe_value", 0.15)),
            pe_threshold=float(params.get("pe_threshold", 25.0)),
            roe_threshold=float(params.get("roe_threshold", 0.10)),
            initial_capital=initial_capital,
        )
    if strategy == "news_sentiment":
        return run_news_sentiment_strategy(
            df,
            sentiment_scores=list(params.get("sentiment_scores", [])),
            sentiment_positive_threshold=float(params.get("sentiment_positive_threshold", 0.20)),
            sentiment_negative_threshold=float(params.get("sentiment_negative_threshold", -0.20)),
            initial_capital=initial_capital,
        )
    if strategy == "pair_trading":
        return run_pair_trading_strategy(
            df,
            pair_secondary_close_prices=list(params.get("pair_secondary_close_prices", [])),
            pair_window=int(params.get("pair_window", 20)),
            pair_entry_z=float(params.get("pair_entry_z", 2.0)),
            pair_exit_z=float(params.get("pair_exit_z", 0.5)),
            initial_capital=initial_capital,
        )
    if strategy == "macro_factor":
        return run_macro_factor_strategy(
            df,
            macro_interest_rates=list(params.get("macro_interest_rates", [])),
            macro_exchange_rates=list(params.get("macro_exchange_rates", [])),
            macro_signal_window=int(params.get("macro_signal_window", 10)),
            macro_long_threshold=float(params.get("macro_long_threshold", 0.001)),
            macro_short_threshold=float(params.get("macro_short_threshold", -0.001)),
            initial_capital=initial_capital,
        )
    raise ValueError(f"不支持的策略类型：{strategy}")
