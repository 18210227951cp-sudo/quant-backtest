from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

import requests
from pypdf import PdfReader

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_BASE_URL = "https://api.openai.com/v1"
MAX_PAPER_CHARS = 30000

PROMPT_TEMPLATE = """你是一个帮助用户快速理解学术论文的助手。请基于给定论文内容，严格按下面格式输出 Markdown。

# {title}

## 1. 一句话总结
- 用一句中文讲清这篇论文做了什么、解决什么问题。

## 2. Problem
- 作者要解决什么问题？
- 这个问题为什么重要？
- 现有方法的主要瓶颈是什么？

## 3. Core Idea
- 论文最核心的想法是什么？
- 与已有方法最大的区别是什么？
- 这个方法为什么可能有效？

## 4. Method
- 请把方法拆成 3-6 个步骤。
- 每一步写清输入、处理、输出。
- 明确指出哪一步是关键创新。

## 5. Evidence
- 作者用什么实验来证明有效？
- 最关键的结果表/图说明了什么？
- 提升是否显著且公平？

## 6. Limitation
- 这篇论文有哪些局限？
- 哪些前提条件下它才成立？
- 哪些地方可能有夸大？

## 7. Transfer
- 如果迁移到量化研究 / 策略研究 / 时序预测，有哪些可借鉴点？
- 哪些模块可以复用？
- 哪些地方需要改造？

## 8. 最后结论
- 是否值得精读：是/否 + 原因
- 是否值得复现：是/否 + 原因
- 是否值得跟踪：是/否 + 原因
- 3 个核心创新点
- 3 个关键风险点

要求：
1. 全部用中文回答。
2. 不要空泛复述摘要，要强调“问题-方法-证据-局限”。
3. 如果论文正文里没有足够证据，就明确写“论文内容未明确说明”。
4. 保持简洁，适合快速阅读。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="把论文 PDF 生成为 Markdown 笔记")
    parser.add_argument("pdf", help="论文 PDF 文件路径")
    parser.add_argument(
        "--notes-dir",
        default="paper-workflow/notes",
        help="输出 Markdown 笔记目录，默认 paper-workflow/notes",
    )
    return parser.parse_args()



def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    parts: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            parts.append(text)
    full_text = "\n\n".join(parts)
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)
    return full_text.strip()



def guess_title(text: str, pdf_path: Path) -> str:
    for line in text.splitlines()[:20]:
        clean = " ".join(line.strip().split())
        if len(clean) >= 12 and not re.search(r"arXiv|Abstract|摘要", clean, re.IGNORECASE):
            return clean[:200]
    return pdf_path.stem



def build_messages(title: str, paper_text: str) -> list[dict[str, str]]:
    truncated_text = paper_text[:MAX_PAPER_CHARS]
    prompt = PROMPT_TEMPLATE.format(title=title)
    user_content = (
        f"论文标题：{title}\n\n"
        "下面是论文提取出的正文内容。请只基于这些内容做结构化分析。\n\n"
        f"{truncated_text}"
    )
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_content},
    ]



def call_model(messages: list[dict[str, str]]) -> str:
    api_key = os.getenv("PAPER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("缺少 API Key。请先设置 PAPER_API_KEY 或 OPENAI_API_KEY。")

    base_url = (os.getenv("PAPER_BASE_URL") or os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    model = os.getenv("PAPER_MODEL") or DEFAULT_MODEL
    url = f"{base_url}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
    }

    response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=180)
    if response.status_code >= 400:
        raise RuntimeError(f"模型调用失败：{response.status_code} {response.text}")

    data = response.json()
    return data["choices"][0]["message"]["content"].strip()



def save_note(notes_dir: Path, pdf_path: Path, content: str) -> Path:
    notes_dir.mkdir(parents=True, exist_ok=True)
    output_path = notes_dir / f"{pdf_path.stem}.md"
    header = (
        f"<!-- generated_at: {datetime.now().isoformat(timespec='seconds')} -->\n"
        f"<!-- source_pdf: {pdf_path.resolve()} -->\n\n"
    )
    output_path.write_text(header + content + "\n", encoding="utf-8")
    return output_path



def main() -> None:
    args = parse_args()
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 文件不存在：{pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("请传入 PDF 文件。")

    paper_text = extract_pdf_text(pdf_path)
    if not paper_text:
        raise ValueError("PDF 没有提取出有效文本，请换一篇可复制文本的论文 PDF。")

    title = guess_title(paper_text, pdf_path)
    messages = build_messages(title, paper_text)
    note = call_model(messages)
    output_path = save_note(Path(args.notes_dir), pdf_path, note)

    print(f"已生成笔记：{output_path}")


if __name__ == "__main__":
    main()
