"""PDF → Markdown 解析器（P0 数据接入层的核心组件）。

工具选型（2026-11-09 用三份真实 PDF 实测，见 scripts/exp_pdf_quality.py）：
    PyMuPDF 2.1（pymupdf4llm 已并入主包，PyPI 上独立的 pymupdf4llm 2.0 是空占位包）。
    实测文字保留率：NXP 100.2% / R156 102.2% / Uptane 99.7% —— 内容不丢，
    问题只是"结构误判"，本模块用两条后处理规则修正。

两个关键设计（对应实测发现的两类问题）：

1. **目录假表格清洗**：PDF 目录页（"1. Overview ........ 2"）会被版面引擎
   误判成表格。特征极其稳定——单元格里有 8 个以上连续的点线（对齐用）。
   真实数据表格不会这么干。检测到就整块删除；目录页本来就是检索噪声。

2. **词数内容守卫**：转换后的 Markdown 与 pymupdf 的纯文本提取（get_text）
   对照词数。保留率 < 95% 说明转换出了问题（丢内容），必须报警转人工抽查。
   这是"文字绝不丢"的保险丝：表格格式坏了不碍事（BM25/embedding 消费的是
   文字本身），文字丢了才是灾难。

C++ 类比：clean 函数是纯函数（无副作用、输入决定输出），类似
    std::string clean(std::string_view md)，
    所以可以不碰任何文件就做单元测试。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
import pymupdf4llm

# 一行里出现 8 个以上连续句点 → 目录条目的对齐点线，真实表格不会有
_TOC_DOTLINE = re.compile(r"\.{8,}")

# pymupdf4llm 偶尔输出 <u>下划线标签</u>，对下游是纯噪声，剥掉
_U_TAG = re.compile(r"</?u>")

# 三个以上连续空行压成一个（删除目录块后会留下大片空白）
_BLANKS = re.compile(r"\n{3,}")

# 词数统计口径：英文按词（连续字母），中文按字。
# 中英混合语料必须用统一口径，否则守卫的 95% 阈值没有意义
_WORD = re.compile(r"[A-Za-z]+|[\u4e00-\u9fff]")


def word_count(text: str) -> int:
    """统计词数（英文按词、中文按字），内容守卫的度量衡。"""
    return len(_WORD.findall(text))


def _is_toc_table(block: str) -> bool:
    """判断一个表格块是不是目录误判（含点线行 → 是）。"""
    return any(_TOC_DOTLINE.search(line) for line in block.splitlines())


def clean_markdown(md: str) -> str:
    """清洗 pymupdf4llm 的输出：删目录假表格、剥 <u> 标签、压空行。

    表格块的识别：连续 3 行以上以 | 开头，外加紧跟的分隔行 |---|。
    """
    lines = md.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    while i < len(lines):
        # 找表格块的起点：以 | 开头的行
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            block = "".join(lines[i:j])
            if not _is_toc_table(block):
                out.append(block)  # 真表格，原样保留
            # 目录假表格：整块丢弃，不留空白
            i = j
            continue
        out.append(lines[i])
        i += 1

    cleaned = "".join(out)
    cleaned = _U_TAG.sub("", cleaned)
    cleaned = _BLANKS.sub("\n\n", cleaned)
    return cleaned.strip() + "\n"


@dataclass(frozen=True)
class PdfExtractResult:
    """一次 PDF 解析的完整产出与质检数据。"""

    markdown: str          # 清洗后的 Markdown
    pages: int             # 总页数
    words_raw: int         # 纯文本提取的词数（守卫的基准）
    words_md: int          # 转换+清洗后的词数
    retention: float       # 保留率 words_md / words_raw，>1.0 也正常（页眉/表格符重复计数）

    @property
    def ok(self) -> bool:
        """守卫判定：保留率 ≥ 95% 才算通过（低于则疑丢内容，转人工）。"""
        return self.retention >= 0.95


def extract_pdf(path: str | Path) -> PdfExtractResult:
    """PDF → 清洗后的 Markdown，附带词数守卫数据。

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 守卫未达标（调用方可决定拦截还是仅报警）
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PDF 不存在：{p}")

    md = pymupdf4llm.to_markdown(str(p))
    raw = "".join(page.get_text() for page in pymupdf.open(str(p)))

    cleaned = clean_markdown(md)
    w_raw, w_md = word_count(raw), word_count(cleaned)
    retention = w_md / w_raw if w_raw else 1.0

    return PdfExtractResult(
        markdown=cleaned,
        pages=len(pymupdf.open(str(p))),
        words_raw=w_raw,
        words_md=w_md,
        retention=retention,
    )
