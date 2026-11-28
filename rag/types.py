"""核心数据结构定义。

C++ 类比：
    @dataclass 约等于一个 struct，默认自动生成 __init__ / __repr__ / __eq__，
    不用像 C++ 那样手写构造函数和 operator==。
    frozen=True 表示实例不可变（字段是只读的），类似把所有成员声明成 const，
    可以避免"数据在某处被意外改掉"这类极难排查的 bug。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """一篇原始文档。

    Attributes:
        doc_id: 相对 source 目录的路径，作为稳定标识（不会因为绝对路径变化而失效）
        source_path: 绝对路径，方便直接打开原文件核对
        text: 全文内容（**已剥离 YAML front matter**，见 loader.parse_front_matter：
              字符偏移是相对正文而非磁盘原文件的，这是 V2 已知且接受的约定）
        metadata: 语料元数据（source_id / category / language / origin_url …），
                  由 ingest_sources.py 写进 front matter，loader 解析还原。
                  引用溯源与按来源过滤检索都靠它。
    """

    doc_id: str
    source_path: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """一个文档切片，是检索的最小单位。

    Attributes:
        chunk_id: 全局自增序号。**同时也是向量库内部的 ID** ——
                  这是 FAISS 与元数据之间唯一的纽带，详见 store_faiss.py 的注释
        text: 切片文本
        doc_id: 所属文档的标识
        start_char / end_char: 在原文中的字符区间，用于精确溯源
        metadata: 继承自所属 Document 的语料元数据（同一篇文档的所有块相同）
    """

    chunk_id: int
    text: str
    doc_id: str
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Scored:
    """检索结果的一项：一个切片 + 它的相似度分数。

    Attributes:
        chunk: 命中的切片
        score: 相似度。因为向量已 L2 归一化且用 IndexFlatIP，
               这里实际就是余弦相似度，取值范围 [-1, 1]
    """

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Answer:
    """最终的问答结果。

    Attributes:
        text: LLM 生成的答案（echo 模式下为空字符串）
        citations: 本次使用的引用来源，顺序与 Prompt 里的 [1][2] 编号一致
        prompt: 原样保留完整 Prompt。
                这是刻意的设计 —— RAG 出问题时八成出在"喂给模型的东西不对"，
                保留 Prompt 才能事后复盘和 diff
    """

    text: str
    citations: list[Scored] = field(default_factory=list)
    prompt: str = ""
