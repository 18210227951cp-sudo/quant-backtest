from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import requests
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


def _normalize_symbol(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if not symbol:
        raise ValueError("股票代码不能为空。")

    if "." in symbol:
        code, suffix = symbol.split(".", 1)
        if not code.isdigit() or len(code) != 6:
            raise ValueError(f"股票代码格式错误：{symbol}")
        suffix = suffix.upper()
        if suffix not in {"SS", "SZ", "BJ"}:
            raise ValueError(f"不支持的交易所后缀：{suffix}。请使用 .SS / .SZ / .BJ")
        return f"{code}.{suffix}"

    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError(
            f"股票代码格式错误：{symbol}。请输入 6 位数字代码，或带后缀格式如 600519.SS / 300750.SZ"
        )

    if symbol.startswith(("600", "601", "603", "605", "688", "689")):
        return f"{symbol}.SS"
    if symbol.startswith(("000", "001", "002", "003", "300", "301")):
        return f"{symbol}.SZ"
    if symbol.startswith(("430", "831", "832", "833", "834", "835", "836", "837", "838", "839", "870", "871", "872", "873", "874", "875", "876", "877", "878", "879")):
        return f"{symbol}.BJ"

    raise ValueError(
        f"无法自动识别交易所：{symbol}。请直接使用带后缀格式，如 600519.SS / 000001.SZ"
    )


def _fetch_by_eastmoney(symbol: str, start: str, end: str) -> pd.DataFrame:
    normalized = _normalize_symbol(symbol)
    code, market = normalized.split(".")
    secid_prefix = {"SZ": "0", "SS": "1", "BJ": "0"}.get(market, "0")
    secid = f"{secid_prefix}.{code}"

    start_fmt = pd.to_datetime(start).strftime("%Y%m%d")
    end_fmt = pd.to_datetime(end).strftime("%Y%m%d")

    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    params = {
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
        "beg": start_fmt,
        "end": end_fmt,
        "rtntype": "6",
        "klt": "101",
        "fqt": "0",
        "secid": secid,
    }
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://quote.eastmoney.com/",
    }

    with _without_proxies():
        resp = requests.get(url, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        payload = resp.json()

    data = payload.get("data") or {}
    klines = data.get("klines") or []
    if not klines:
        raise ValueError("东方财富返回空数据")

    rows = []
    for item in klines:
        parts = str(item).split(",")
        if len(parts) < 6:
            continue
        rows.append(
            {
                "Date": parts[0],
                "Open": parts[1],
                "Close": parts[2],
                "High": parts[3],
                "Low": parts[4],
                "Volume": parts[5],
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("东方财富解析后为空")

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    return _normalize_columns(df)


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
    normalized_symbol = _normalize_symbol(symbol)
    downloaded = yf.download(normalized_symbol, start=start, end=end, progress=False, timeout=15)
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

    normalized_symbol = _normalize_symbol(symbol)
    pure_symbol = normalized_symbol.split(".")[0].strip()
    if not pure_symbol.isdigit() or len(pure_symbol) != 6:
        raise ValueError(f"股票代码格式错误：{symbol}，A股应为 6 位数字 + .SS/.SZ（如 600519.SS）")

    start_fmt = pd.to_datetime(start).strftime("%Y%m%d")
    end_fmt = pd.to_datetime(end).strftime("%Y%m%d")

    with _without_proxies():
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                df = ak.stock_zh_a_hist(
                    symbol=pure_symbol,
                    period="daily",
                    start_date=start_fmt,
                    end_date=end_fmt,
                    adjust="",
                )
                last_exc = None
                break
            except Exception as e:
                last_exc = e
                time.sleep(0.8 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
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
    normalized_symbol = _normalize_symbol(symbol)

    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)

    safe_symbol = _safe_filename_part(normalized_symbol)
    safe_start = _safe_filename_part(start)
    safe_end = _safe_filename_part(end)
    cache_path = data_dir / f"{safe_symbol}_{safe_start}_{safe_end}.csv"

    if cache_path.exists():
        df = pd.read_csv(cache_path)
        df = _normalize_columns(df)
    else:
        errors: list[str] = []
        try:
            df = _fetch_by_eastmoney(normalized_symbol, start, end)
        except Exception as e_em:
            errors.append(f"eastmoney失败: {e_em}")
            try:
                df = _fetch_by_yfinance(normalized_symbol, start, end)
            except Exception as e:
                errors.append(f"yfinance失败: {e}")
                try:
                    try:
                        with _without_proxies():
                            df = _fetch_by_yfinance(normalized_symbol, start, end)
                    except Exception as e_no_proxy:
                        errors.append(f"yfinance(不走代理)失败: {e_no_proxy}")
                        df = _fetch_by_akshare(normalized_symbol, start, end)
                except Exception as e2:
                    errors.append(f"akshare失败: {e2}")
                    raise ValueError(
                        "数据获取失败。请检查网络、股票代码与日期范围。\n"
                        f"symbol={normalized_symbol}, start={start}, end={end}\n"
                        + "\n".join(errors)
                    ) from e2
        df.to_csv(cache_path, index=False)

    if df is None or df.empty:
        raise ValueError(
            f"数据为空：symbol={normalized_symbol}, start={start}, end={end}。请检查股票代码格式（支持直接输入 6 位代码，如 600519 / 000001 / 688256）与日期范围。"
        )

    return _normalize_columns(df)
