## 技术栈（极简原则）
- 后端：Python 3.10+ / FastAPI / pandas / numpy / yfinance
- 前端：单文件HTML + TailwindCSS（CDN） + ECharts（CDN），不需要Node.js
- 数据存储：本地CSV文件缓存，无数据库
- 启动命令：uvicorn main:app --reload，访问 http://localhost:8000

## 项目目录结构
```text
quant-backtest/
├── main.py
├── backtest.py
├── data_loader.py
├── requirements.txt
├── .gitignore
├── README.md
├── docs/
│   ├── RESEARCH.md
│   ├── PRD.md
│   └── TECH_DESIGN.md
├── static/
│   └── index.html
└── data/
```

## API接口设计
- POST /api/backtest — 接收回测参数，返回结果JSON
- GET  /api/health  — 健康检查，返回 {"status": "ok"}
- GET  /           — 返回前端页面 index.html

## BacktestRequest 数据结构
```json
{
  "symbol": "600519.SS",
  "start_date": "2020-01-01",
  "end_date": "2024-12-31",
  "short_window": 5,
  "long_window": 20,
  "initial_capital": 100000
}
```

## BacktestResponse 数据结构
```json
{
  "dates": ["2020-01-02", "..."],
  "portfolio_values": [100000, "..."],
  "benchmark_values": [100000, "..."],
  "trades": [
    {"date": "2020-03-15", "action": "BUY", "price": 1200.0, "shares": 83, "value": 99600.0}
  ],
  "stats": {
    "total_return": 45.2,
    "annual_return": 9.8,
    "max_drawdown": -18.3,
    "sharpe_ratio": 0.87,
    "win_rate": 58.3,
    "total_trades": 24
  }
}
```
