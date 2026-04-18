from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backtest import run_double_ma_strategy
from data_loader import get_stock_data


class BacktestRequest(BaseModel):
    symbol: str = Field(..., examples=["600519.SS"])
    start_date: str = Field(..., examples=["2020-01-01"])
    end_date: str = Field(..., examples=["2024-12-31"])
    short_window: int = Field(..., ge=2, le=50)
    long_window: int = Field(..., ge=10, le=200)
    initial_capital: float = Field(..., gt=0)


class Trade(BaseModel):
    date: str
    action: Literal["BUY", "SELL"]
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


@app.post("/api/backtest", response_model=BacktestResponse)
def backtest(req: BacktestRequest) -> dict[str, Any]:
    try:
        df = get_stock_data(req.symbol, req.start_date, req.end_date)
        result = run_double_ma_strategy(df, req.short_window, req.long_window, req.initial_capital)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
