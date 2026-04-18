from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import yfinance as yf


def _safe_filename_part(value: str) -> str:
    return (
        value.strip()
        .replace(" ", "")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace("*", "_")
        .replace("?", "_")
        .replace('"', "_")
        .replace("<", "_")
        .replace(">", "_")
        .replace("|", "_")
    )


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少必要列：{missing}")
    out = df[required_cols].copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values("Date").reset_index(drop=True)
    return out


@contextmanager
def _without_proxies() -> None:
    keys = [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ]
    saved: dict[str, str | None] = {k: os.environ.get(k) for k in keys}
    try:
        for k in keys:
            os.environ.pop(k, None)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _fetch_by_yfinance(symbol: str, start: str, end: str) -> pd.DataFrame:
    downloaded = yf.download(symbol, start=start, end=end, progress=False, timeout=15)
    if downloaded is None or downloaded.empty:
        raise ValueError("yfinance 返回空数据")

    if isinstance(downloaded.columns, pd.MultiIndex):
        downloaded.columns = [c[0] for c in downloaded.columns]

    df = downloaded.reset_index()
    date_col = "Date" if "Date" in df.columns else ("Datetime" if "Datetime" in df.columns else None)
    if date_col is None:
        raise ValueError("yfinance 数据缺少日期列（Date/Datetime）")

    df = df.rename(columns={date_col: "Date"})
    return _normalize_columns(df)


def _fetch_by_akshare(symbol: str, start: str, end: str) -> pd.DataFrame:
    try:
        import akshare as ak
    except Exception as e:
        raise ValueError(
            "未安装 akshare，且 yfinance 获取失败。请执行：pip install akshare==1.17.52"
        ) from e

    pure_symbol = symbol.split(".")[0].strip()
    if not pure_symbol.isdigit() or len(pure_symbol) != 6:
        raise ValueError(f"股票代码格式错误：{symbol}，A股应为 6 位数字 + .SS/.SZ（如 600519.SS）")

    start_fmt = pd.to_datetime(start).strftime("%Y%m%d")
    end_fmt = pd.to_datetime(end).strftime("%Y%m%d")

    with _without_proxies():
        df = ak.stock_zh_a_hist(
            symbol=pure_symbol,
            period="daily",
            start_date=start_fmt,
            end_date=end_fmt,
            adjust="",
        )
    if df is None or df.empty:
        raise ValueError("akshare 返回空数据")

    rename_map = {
        "日期": "Date",
        "开盘": "Open",
        "最高": "High",
        "最低": "Low",
        "收盘": "Close",
        "成交量": "Volume",
    }
    df = df.rename(columns=rename_map)
    return _normalize_columns(df)


def get_stock_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    safe_symbol = _safe_filename_part(symbol)
    safe_start = _safe_filename_part(start)
    safe_end = _safe_filename_part(end)
    cache_path = data_dir / f"{safe_symbol}_{safe_start}_{safe_end}.csv"

    if cache_path.exists():
        df = pd.read_csv(cache_path)
        df = _normalize_columns(df)
    else:
        errors: list[str] = []
        try:
            df = _fetch_by_yfinance(symbol, start, end)
        except Exception as e:
            errors.append(f"yfinance失败: {e}")
            try:
                try:
                    with _without_proxies():
                        df = _fetch_by_yfinance(symbol, start, end)
                except Exception as e_no_proxy:
                    errors.append(f"yfinance(不走代理)失败: {e_no_proxy}")
                    df = _fetch_by_akshare(symbol, start, end)
            except Exception as e2:
                errors.append(f"akshare失败: {e2}")
                raise ValueError(
                    "数据获取失败。请检查网络、股票代码与日期范围。\n"
                    f"symbol={symbol}, start={start}, end={end}\n"
                    + "\n".join(errors)
                ) from e2
        df.to_csv(cache_path, index=False)

    if df is None or df.empty:
        raise ValueError(
            f"数据为空：symbol={symbol}, start={start}, end={end}。请检查股票代码格式（如 600519.SS / 000001.SZ）与日期范围。"
        )

    return _normalize_columns(df)
