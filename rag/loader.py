"""文档加载：扫描目录，把 .md / .txt 读成 Document 列表。

两个容易被忽略但很重要的设计点：

1. **必须排序**。文件遍历顺序不排序的话，每次运行的 chunk_id 都可能不同，
   索引就不可复现，你也无法判断"两次建索引结果是否一致"。
   排序是"可复现性"的第一道保障。

2. **doc_id 用相对路径**。绝对路径会因为换电脑、换盘符而失效，
   相对路径才是稳定的标识。绝对路径另外存在 source_path 里备用。
"""

from __future__ import annotations

from pathlib import Path

import yaml

from rag.types import Document

# 第一版只支持纯文本格式。PDF/Word 需要额外解析器，刻意留到后续版本。
SUPPORTED_EXTS = {".md", ".markdown", ".txt"}

# 依次尝试的编码。中文环境最常见的坑是 GBK 文件被当 UTF-8 读，结果是乱码。
_ENCODINGS = ("utf-8", "utf-8-sig", "gbk")


def read_text(path: Path) -> str:
    """读取单个文件，依次尝试多种编码。

    Raises:
        UnicodeDecodeError: 所有候选编码都失败时抛出，并带上文件路径便于定位
    """
    last_err: Exception | None = None
    for enc in _ENCODINGS:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError as e:  # noqa: PERF203 - 编码逐个试，本来就要重试
            last_err = e
    raise UnicodeDecodeError(
        "utf-8",
        b"",
        0,
        1,
        f"无法用 {_ENCODINGS} 中的任一编码读取文件：{path}",
    ) from last_err


def parse_front_matter(text: str) -> tuple[dict, str]:
    """分离 YAML front matter 与正文。

    ingest_sources.py 产出的语料文件头部长这样（元数据来自 manifest）：

        ---
        source_id: OTA003
        category: OTA_SOP
        language: en
        ---
        （正文从这里开始）

    返回 (metadata, body)。没有 front matter 时返回 ({}, 原文)，
    所以 V1 时代的手写 md 文件依然兼容。

    注意：返回的 body 是"正文"，后续所有字符偏移都相对它。
    front matter 不进 embedding（那会给每个 chunk 注入重复的模板文本，
    稀释真正的内容信号——和 bge query 前缀稀释分数是同一个道理）。
    """
    if not text.startswith("---\n"):
        return {}, text
    # 找闭合的 --- 行（只在前 64 行里找，防止正文里的 --- 误伤）
    lines = text.split("\n")
    for i in range(1, min(len(lines), 64)):
        if lines[i].strip() == "---":
            meta_text = "\n".join(lines[1:i])
            body = "\n".join(lines[i + 1 :]).lstrip("\n")
            try:
                meta = yaml.safe_load(meta_text) or {}
            except yaml.YAMLError:
                return {}, text  # 头部坏了就当普通文档处理，不硬报错
            return (meta if isinstance(meta, dict) else {}), body
    return {}, text


def load_dir(source_dir: str | Path, exts: set[str] | None = None) -> list[Document]:
    """递归扫描目录，返回所有文档的 Document 列表。

    Args:
        source_dir: 源文档目录
        exts: 允许扩展名集合，默认取 SUPPORTED_EXTS

    Returns:
        按 doc_id 排序后的 Document 列表（保证可复现）

    Raises:
        FileNotFoundError: 目录不存在
    """
    root = Path(source_dir)
    if not root.exists():
        raise FileNotFoundError(f"源文档目录不存在：{root}")

    allow = exts or SUPPORTED_EXTS

    docs: list[Document] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in allow:
            continue

        text = read_text(path)
        if not text.strip():
            # 空文件直接跳过，不参与索引，否则会产生没有意义的切片
            continue

        # V2：分离 front matter，元数据进 Document.metadata，正文进 text
        meta, body = parse_front_matter(text)
        if not body.strip():
            continue  # 只有元数据头没有正文的空壳，跳过

        # as_posix() 把 Windows 的反斜杠统一成正斜杠，保证 doc_id 跨平台一致
        doc_id = path.relative_to(root).as_posix()
        docs.append(Document(doc_id=doc_id, source_path=str(path.resolve()),
                             text=body, metadata=meta))

    # 排序：可复现性的关键
    docs.sort(key=lambda d: d.doc_id)
    return docs
