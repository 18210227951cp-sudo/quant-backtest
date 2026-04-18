from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class _Position:
    cash: float
    shares: int
    entry_price: float | None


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


def run_double_ma_strategy(
    df: pd.DataFrame, short_window: int, long_window: int, initial_capital: float
) -> dict[str, Any]:
    if short_window >= long_window:
        raise ValueError("参数错误：短期均线周期必须小于长期均线周期。")
    if initial_capital <= 0:
        raise ValueError("参数错误：初始资金必须为正数。")
    if df is None or df.empty:
        raise ValueError("数据为空，无法回测。")
    if "Date" not in df.columns or "Close" not in df.columns:
        raise ValueError("数据格式错误：必须包含 Date 与 Close 列。")

    data = df.copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date").reset_index(drop=True)

    if len(data) < long_window + 2:
        raise ValueError("数据长度不足：日期范围太短，无法计算长期均线。请扩大日期范围后重试。")

    data["ma_short"] = data["Close"].rolling(window=int(short_window), min_periods=int(short_window)).mean()
    data["ma_long"] = data["Close"].rolling(window=int(long_window), min_periods=int(long_window)).mean()

    pos = _Position(cash=float(initial_capital), shares=0, entry_price=None)
    trades: list[dict[str, Any]] = []

    dates: list[str] = []
    portfolio_values: list[float] = []

    first_close = float(data.loc[0, "Close"])
    benchmark_shares = float(initial_capital) / first_close if first_close > 0 else 0.0
    benchmark_values: list[float] = []

    for i in range(len(data)):
        row = data.loc[i]
        price = float(row["Close"])
        dt = row["Date"]

        if i > 0:
            prev = data.loc[i - 1]
            s0, l0 = prev["ma_short"], prev["ma_long"]
            s1, l1 = row["ma_short"], row["ma_long"]

            can_signal = pd.notna(s0) and pd.notna(l0) and pd.notna(s1) and pd.notna(l1)
            if can_signal:
                golden_cross = float(s0) <= float(l0) and float(s1) > float(l1)
                death_cross = float(s0) >= float(l0) and float(s1) < float(l1)

                if golden_cross and pos.shares == 0:
                    buy_cash = pos.cash * 0.9
                    buy_shares = int(buy_cash // price) if price > 0 else 0
                    if buy_shares > 0:
                        cost = buy_shares * price
                        pos.cash -= cost
                        pos.shares += buy_shares
                        pos.entry_price = price
                        trades.append(
                            {
                                "date": _to_date_str(dt),
                                "action": "BUY",
                                "price": round(price, 4),
                                "shares": buy_shares,
                                "value": round(cost, 2),
                            }
                        )
                elif death_cross and pos.shares > 0:
                    proceeds = pos.shares * price
                    sell_shares = pos.shares
                    pos.cash += proceeds
                    pos.shares = 0
                    pos.entry_price = None
                    trades.append(
                        {
                            "date": _to_date_str(dt),
                            "action": "SELL",
                            "price": round(price, 4),
                            "shares": sell_shares,
                            "value": round(proceeds, 2),
                        }
                    )

        dates.append(_to_date_str(dt))
        portfolio_values.append(round(pos.cash + pos.shares * price, 2))
        benchmark_values.append(round(benchmark_shares * price, 2))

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
        "dates": dates,
        "portfolio_values": portfolio_values,
        "benchmark_values": benchmark_values,
        "trades": trades,
        "stats": stats,
    }
