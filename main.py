from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backtest import run_strategy
from data_loader import get_stock_data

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


class BacktestRequest(BaseModel):
    symbol: str = Field(..., examples=["600519", "600519.SS", "300750.SZ"])
    start_date: str = Field(..., examples=["2020-01-01"])
    end_date: str = Field(..., examples=["2024-12-31"])
    strategy: StrategyType = Field(default="ma")
    initial_capital: float = Field(..., gt=0)

    short_window: int = Field(default=5, ge=2, le=50)
    long_window: int = Field(default=20, ge=10, le=200)

    rsi_period: int = Field(default=14, ge=2, le=60)
    oversold: float = Field(default=30, gt=0, lt=100)
    overbought: float = Field(default=70, gt=0, lt=100)

    fast_period: int = Field(default=12, ge=2, le=60)
    slow_period: int = Field(default=26, ge=2, le=120)
    signal_period: int = Field(default=9, ge=2, le=60)

    breakout_window: int = Field(default=20, ge=5, le=250)
    stop_window: int = Field(default=10, ge=2, le=250)

    bollinger_window: int = Field(default=20, ge=5, le=250)
    bollinger_std_mult: float = Field(default=2.0, gt=0.1, le=5.0)

    divergence_window: int = Field(default=5, ge=2, le=120)
    min_price_change: float = Field(default=0.01, gt=0.0, lt=0.5)
    min_volume_change: float = Field(default=0.05, gt=0.0, lt=3.0)

    pe_value: float = Field(default=15.0, gt=0.0, le=5000.0)
    roe_value: float = Field(default=0.15, ge=-1.0, le=5.0)
    pe_threshold: float = Field(default=25.0, gt=0.0, le=5000.0)
    roe_threshold: float = Field(default=0.10, ge=-1.0, le=5.0)

    sentiment_scores: list[float] = Field(default_factory=list)
    sentiment_positive_threshold: float = Field(default=0.20, ge=-1.0, le=1.0)
    sentiment_negative_threshold: float = Field(default=-0.20, ge=-1.0, le=1.0)

    pair_symbol: str = Field(default="")
    pair_secondary_close_prices: list[float] = Field(default_factory=list)
    pair_window: int = Field(default=20, ge=5, le=250)
    pair_entry_z: float = Field(default=2.0, gt=0.0, le=10.0)
    pair_exit_z: float = Field(default=0.5, ge=0.0, le=10.0)

    macro_interest_rates: list[float] = Field(default_factory=list)
    macro_exchange_rates: list[float] = Field(default_factory=list)
    macro_signal_window: int = Field(default=10, ge=2, le=120)
    macro_long_threshold: float = Field(default=0.001, ge=-1.0, le=1.0)
    macro_short_threshold: float = Field(default=-0.001, ge=-1.0, le=1.0)


class BacktestCsvRequest(BaseModel):
    csv_text: str
    start_date: str = Field(..., examples=["2020-01-01"])
    end_date: str = Field(..., examples=["2024-12-31"])
    strategy: StrategyType = Field(default="ma")
    initial_capital: float = Field(..., gt=0)

    short_window: int = Field(default=5, ge=2, le=50)
    long_window: int = Field(default=20, ge=10, le=200)

    rsi_period: int = Field(default=14, ge=2, le=60)
    oversold: float = Field(default=30, gt=0, lt=100)
    overbought: float = Field(default=70, gt=0, lt=100)

    fast_period: int = Field(default=12, ge=2, le=60)
    slow_period: int = Field(default=26, ge=2, le=120)
    signal_period: int = Field(default=9, ge=2, le=60)

    breakout_window: int = Field(default=20, ge=5, le=250)
    stop_window: int = Field(default=10, ge=2, le=250)

    bollinger_window: int = Field(default=20, ge=5, le=250)
    bollinger_std_mult: float = Field(default=2.0, gt=0.1, le=5.0)

    divergence_window: int = Field(default=5, ge=2, le=120)
    min_price_change: float = Field(default=0.01, gt=0.0, lt=0.5)
    min_volume_change: float = Field(default=0.05, gt=0.0, lt=3.0)

    pe_value: float = Field(default=15.0, gt=0.0, le=5000.0)
    roe_value: float = Field(default=0.15, ge=-1.0, le=5.0)
    pe_threshold: float = Field(default=25.0, gt=0.0, le=5000.0)
    roe_threshold: float = Field(default=0.10, ge=-1.0, le=5.0)

    sentiment_scores: list[float] = Field(default_factory=list)
    sentiment_positive_threshold: float = Field(default=0.20, ge=-1.0, le=1.0)
    sentiment_negative_threshold: float = Field(default=-0.20, ge=-1.0, le=1.0)

    pair_symbol: str = Field(default="")
    pair_secondary_close_prices: list[float] = Field(default_factory=list)
    pair_window: int = Field(default=20, ge=5, le=250)
    pair_entry_z: float = Field(default=2.0, gt=0.0, le=10.0)
    pair_exit_z: float = Field(default=0.5, ge=0.0, le=10.0)

    macro_interest_rates: list[float] = Field(default_factory=list)
    macro_exchange_rates: list[float] = Field(default_factory=list)
    macro_signal_window: int = Field(default=10, ge=2, le=120)
    macro_long_threshold: float = Field(default=0.001, ge=-1.0, le=1.0)
    macro_short_threshold: float = Field(default=-0.001, ge=-1.0, le=1.0)


class Trade(BaseModel):
    date: str
    action: Literal["BUY", "SELL", "SHORT", "COVER"]
    price: float
    shares: int
    value: float


class Stats(BaseModel):
    total_return: float
    annual_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    total_trades: int


class BacktestResponse(BaseModel):
    dates: list[str]
    portfolio_values: list[float]
    benchmark_values: list[float]
    trades: list[Trade]
    stats: Stats


class SentimentTemplateRequest(BaseModel):
    symbol: str | None = Field(default=None, examples=["600519", "600519.SS", "300750.SZ"])
    csv_text: str | None = None
    start_date: str = Field(..., examples=["2020-01-01"])
    end_date: str = Field(..., examples=["2024-12-31"])


class SentimentTemplateResponse(BaseModel):
    dates: list[str]
    sentiment_scores: list[float]


class StrategyTemplateRequest(BaseModel):
    symbol: str | None = Field(default=None, examples=["600519", "600519.SS", "300750.SZ"])
    csv_text: str | None = None
    start_date: str = Field(..., examples=["2020-01-01"])
    end_date: str = Field(..., examples=["2024-12-31"])
    pair_symbol: str | None = Field(default=None, examples=["000001", "000001.SZ"])


class StrategyTemplateResponse(BaseModel):
    dates: list[str]
    pair_secondary_close_prices: list[float]
    macro_interest_rates: list[float]
    macro_exchange_rates: list[float]


class StrategyOption(BaseModel):
    key: StrategyType
    name: str
    description: str


class StrategyListResponse(BaseModel):
    default_strategy: StrategyType
    strategies: list[StrategyOption]


STRATEGY_OPTIONS: list[StrategyOption] = [
    StrategyOption(key="ma", name="双均线", description="短期均线上穿长期均线买入，下穿卖出。"),
    StrategyOption(key="rsi", name="RSI", description="RSI 从超卖区回升买入，从超买区回落卖出。"),
    StrategyOption(key="macd", name="MACD", description="MACD 金叉买入，死叉卖出。"),
    StrategyOption(key="breakout", name="突破", description="突破高点买入，跌破止损位卖出。"),
    StrategyOption(key="bollinger", name="布林带", description="价格上破上轨买入，下破下轨卖出。"),
    StrategyOption(key="volume_divergence", name="量价背离", description="价跌量增买入，价涨量缩卖出。"),
    StrategyOption(key="pe_roe", name="PE/ROE", description="低 PE + 高 ROE 基本面过滤后建仓。"),
    StrategyOption(key="news_sentiment", name="新闻情感", description="情感分数上穿正阈值买入，下破负阈值卖出。"),
    StrategyOption(key="pair_trading", name="配对交易", description="价差偏离均值开仓，回归均值平仓。"),
    StrategyOption(key="macro_factor", name="宏观因子", description="基于利率/汇率因子信号进行多空切换。"),
]

SUPPORTED_STRATEGIES: set[str] = {item.key for item in STRATEGY_OPTIONS}


app = FastAPI(title="quant-backtest")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path("static")
index_path = static_dir / "index.html"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir), check_dir=False), name="static")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "message": "服务运行正常"}


@app.get("/api/strategies", response_model=StrategyListResponse)
def list_strategies() -> StrategyListResponse:
    return StrategyListResponse(default_strategy="ma", strategies=STRATEGY_OPTIONS)


@app.get("/")
def index() -> Any:
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse(
        "<html><body style='font-family: sans-serif;'>"
        "<h2>后端服务已启动</h2>"
        "<p>未找到前端文件：static/index.html</p>"
        "<p>请继续 Phase 3 创建前端页面后刷新本页。</p>"
        "</body></html>"
    )


def _parse_csv_text_to_ohlcv_df(csv_text: str) -> pd.DataFrame:
    if not csv_text or not csv_text.strip():
        raise ValueError("CSV 内容为空。请上传包含日线数据的 CSV 文件。")

    try:
        df = pd.read_csv(io.StringIO(csv_text), sep=None, engine="python")
    except Exception as e:
        raise ValueError("CSV 解析失败。建议导出为 UTF-8 编码的 CSV（逗号分隔）后重试。") from e

    rename_map = {
        "日期": "Date",
        "时间": "Date",
        "date": "Date",
        "datetime": "Date",
        "开盘": "Open",
        "open": "Open",
        "最高": "High",
        "high": "High",
        "最低": "Low",
        "low": "Low",
        "收盘": "Close",
        "close": "Close",
        "成交量": "Volume",
        "volume": "Volume",
    }
    df = df.rename(columns={c: rename_map.get(str(c).strip(), c) for c in df.columns})

    required_cols = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            "CSV 缺少必要列。需要包含以下列（中文或英文均可）："
            + ",".join(required_cols)
            + f"。当前缺少：{missing}"
        )

    out = df[required_cols].copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values("Date").reset_index(drop=True)
    return out


def _req_to_strategy_params(req: BacktestRequest | BacktestCsvRequest) -> dict[str, Any]:
    return {
        "short_window": req.short_window,
        "long_window": req.long_window,
        "rsi_period": req.rsi_period,
        "oversold": req.oversold,
        "overbought": req.overbought,
        "fast_period": req.fast_period,
        "slow_period": req.slow_period,
        "signal_period": req.signal_period,
        "breakout_window": req.breakout_window,
        "stop_window": req.stop_window,
        "bollinger_window": req.bollinger_window,
        "bollinger_std_mult": req.bollinger_std_mult,
        "divergence_window": req.divergence_window,
        "min_price_change": req.min_price_change,
        "min_volume_change": req.min_volume_change,
        "pe_value": req.pe_value,
        "roe_value": req.roe_value,
        "pe_threshold": req.pe_threshold,
        "roe_threshold": req.roe_threshold,
        "sentiment_scores": req.sentiment_scores,
        "sentiment_positive_threshold": req.sentiment_positive_threshold,
        "sentiment_negative_threshold": req.sentiment_negative_threshold,
        "pair_secondary_close_prices": req.pair_secondary_close_prices,
        "pair_window": req.pair_window,
        "pair_entry_z": req.pair_entry_z,
        "pair_exit_z": req.pair_exit_z,
        "macro_interest_rates": req.macro_interest_rates,
        "macro_exchange_rates": req.macro_exchange_rates,
        "macro_signal_window": req.macro_signal_window,
        "macro_long_threshold": req.macro_long_threshold,
        "macro_short_threshold": req.macro_short_threshold,
    }


def _prepare_strategy_params(
    req: BacktestRequest | BacktestCsvRequest,
    df: pd.DataFrame,
) -> dict[str, Any]:
    if req.strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(f"不支持的策略类型：{req.strategy}")

    strategy_params = _req_to_strategy_params(req)
    if req.strategy == "pair_trading" and not strategy_params.get("pair_secondary_close_prices"):
        if not req.pair_symbol.strip():
            raise ValueError("配对交易需要提供 pair_symbol 或 pair_secondary_close_prices。")
        strategy_params["pair_secondary_close_prices"] = _aligned_secondary_close_by_symbol(
            base_df=df,
            pair_symbol=req.pair_symbol.strip(),
            start_date=req.start_date,
            end_date=req.end_date,
        )
    return strategy_params


def _aligned_secondary_close_by_symbol(
    base_df: pd.DataFrame,
    pair_symbol: str,
    start_date: str,
    end_date: str,
) -> list[float]:
    secondary_df = get_stock_data(pair_symbol, start_date, end_date)
    merged = pd.merge(
        base_df[["Date"]],
        secondary_df[["Date", "Close"]].rename(columns={"Close": "pair_close"}),
        on="Date",
        how="left",
    )
    if merged["pair_close"].isna().any():
        raise ValueError("配对股票在部分日期无价格数据，请调整代码或日期范围。")
    return [float(v) for v in merged["pair_close"].tolist()]


def _build_sentiment_template_from_df(df: pd.DataFrame) -> dict[str, Any]:
    dates = [pd.to_datetime(v).strftime("%Y-%m-%d") for v in df["Date"].tolist()]
    # Keep a neutral default template; users can modify values after generation.
    sentiment_scores = [0.0 for _ in dates]
    return {"dates": dates, "sentiment_scores": sentiment_scores}


def _build_strategy_templates_from_df(df: pd.DataFrame) -> dict[str, Any]:
    dates = [pd.to_datetime(v).strftime("%Y-%m-%d") for v in df["Date"].tolist()]
    n = len(dates)
    if n == 0:
        return {
            "dates": [],
            "pair_secondary_close_prices": [],
            "macro_interest_rates": [],
            "macro_exchange_rates": [],
        }

    # Use close price as a baseline placeholder for pair template.
    pair_secondary_close_prices = [round(float(v), 4) for v in df["Close"].tolist()]
    # Neutral macro placeholders; users can overwrite with real series.
    macro_interest_rates = [2.5 for _ in range(n)]
    macro_exchange_rates = [7.1 for _ in range(n)]

    return {
        "dates": dates,
        "pair_secondary_close_prices": pair_secondary_close_prices,
        "macro_interest_rates": macro_interest_rates,
        "macro_exchange_rates": macro_exchange_rates,
    }


@app.post("/api/backtest", response_model=BacktestResponse)
def backtest(req: BacktestRequest) -> dict[str, Any]:
    try:
        df = get_stock_data(req.symbol, req.start_date, req.end_date)
        strategy_params = _prepare_strategy_params(req, df)
        result = run_strategy(
            df,
            strategy=req.strategy,
            initial_capital=req.initial_capital,
            **strategy_params,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/backtest_csv", response_model=BacktestResponse)
def backtest_csv(req: BacktestCsvRequest) -> dict[str, Any]:
    try:
        df = _parse_csv_text_to_ohlcv_df(req.csv_text)
        start_dt = pd.to_datetime(req.start_date)
        end_dt = pd.to_datetime(req.end_date)
        df = df[(df["Date"] >= start_dt) & (df["Date"] <= end_dt)].reset_index(drop=True)
        if df.empty:
            raise ValueError("CSV 在所选日期范围内没有数据，请检查日期范围或 CSV 内容。")
        strategy_params = _prepare_strategy_params(req, df)
        result = run_strategy(
            df,
            strategy=req.strategy,
            initial_capital=req.initial_capital,
            **strategy_params,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/sentiment_template", response_model=SentimentTemplateResponse)
def sentiment_template(req: SentimentTemplateRequest) -> dict[str, Any]:
    try:
        if req.csv_text is not None and req.csv_text.strip():
            df = _parse_csv_text_to_ohlcv_df(req.csv_text)
        else:
            if not req.symbol or not req.symbol.strip():
                raise ValueError("在线模式下请提供 symbol，或在CSV模式下提供 csv_text。")
            df = get_stock_data(req.symbol, req.start_date, req.end_date)

        start_dt = pd.to_datetime(req.start_date)
        end_dt = pd.to_datetime(req.end_date)
        df = df[(df["Date"] >= start_dt) & (df["Date"] <= end_dt)].reset_index(drop=True)
        if df.empty:
            raise ValueError("所选日期范围内没有数据，无法生成情感模板。")

        return _build_sentiment_template_from_df(df)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.post("/api/strategy_templates", response_model=StrategyTemplateResponse)
def strategy_templates(req: StrategyTemplateRequest) -> dict[str, Any]:
    try:
        if req.csv_text is not None and req.csv_text.strip():
            df = _parse_csv_text_to_ohlcv_df(req.csv_text)
        else:
            if not req.symbol or not req.symbol.strip():
                raise ValueError("在线模式下请提供 symbol，或在CSV模式下提供 csv_text。")
            df = get_stock_data(req.symbol, req.start_date, req.end_date)

        start_dt = pd.to_datetime(req.start_date)
        end_dt = pd.to_datetime(req.end_date)
        df = df[(df["Date"] >= start_dt) & (df["Date"] <= end_dt)].reset_index(drop=True)
        if df.empty:
            raise ValueError("所选日期范围内没有数据，无法生成策略模板。")

        templates = _build_strategy_templates_from_df(df)
        if req.pair_symbol and req.pair_symbol.strip():
            templates["pair_secondary_close_prices"] = _aligned_secondary_close_by_symbol(
                base_df=df,
                pair_symbol=req.pair_symbol.strip(),
                start_date=req.start_date,
                end_date=req.end_date,
            )
        return templates
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
