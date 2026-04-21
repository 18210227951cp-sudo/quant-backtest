# A股量化策略回测（Web）

一个本地运行、零付费、5分钟可跑通的 A 股回测小工具。输入参数即可执行策略回测并展示净值曲线、核心指标与交易明细。适合个人量化投资者与学习者快速验证交易想法。

## 快速启动
1. 克隆项目
   ```bash
   git clone <YOUR_REPO_URL>
   cd quant-backtest
   ```
2. 安装依赖
   ```bash
   pip install -r requirements.txt
   ```
3. 启动后端
   ```bash
   uvicorn main:app --reload
   ```
4. 访问页面
   - http://localhost:8000

## 论文速读最小系统
这个项目里现在额外带了一个最小版论文速读脚本：输入 `PDF`，输出结构化 `Markdown` 笔记。

### 第一次使用
1. 安装依赖
   ```bash
   pip install -r requirements.txt
   ```
2. 设置模型 Key
   - PowerShell：
   ```powershell
   $env:OPENAI_API_KEY="你的API Key"
   ```
3. 准备论文 PDF，例如放到项目根目录或 `paper-workflow/pdfs/`
4. 运行脚本
   ```bash
   python analyze_paper.py "paper-workflow/pdfs/你的论文.pdf"
   ```
5. 查看输出结果
   - 默认生成到：`paper-workflow/notes/`

### 可选环境变量
- `OPENAI_API_KEY`：你的 API Key
- `OPENAI_BASE_URL`：兼容 OpenAI 的接口地址，不填默认 `https://api.openai.com/v1`
- `PAPER_MODEL`：模型名，不填默认 `gpt-4o-mini`

### 输出内容
脚本会自动生成一份 Markdown 笔记，包含：
- 一句话总结
- Problem
- Core Idea
- Method
- Evidence
- Limitation
- Transfer
- 是否值得精读 / 复现 / 跟踪

## 股票代码格式
- 现在支持直接输入 **6 位股票代码**，例如：`600519`、`300750`、`688256`
- 也支持带交易所后缀格式：
  - 上交所（沪市）：`xxxxxx.SS`，例如 `600519.SS`
  - 深交所（深市）：`xxxxxx.SZ`，例如 `000001.SZ`、`300750.SZ`
  - 北交所：`xxxxxx.BJ`
- 系统会自动识别大多数 A 股代码的交易所后缀

## 后续迭代路线图
- v1.1（近期）：增加 RSI 超买超卖策略
- v1.2（近期）：增加参数优化扫描（网格搜索最优均线组合）
- v2.0（中期）：替换数据源为 akshare，更稳定可靠
- v2.1（中期）：支持多股票组合回测
- v3.0（远期）：接入 vnpy 实盘接口
