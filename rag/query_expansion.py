"""Query 术语扩展：把中文行业术语扩展成英文同义词，弥补跨语对齐不足。

背景（为什么需要这一层）：
    bge-m3 虽然多语，但对「刷写」「传输数据」这类冷门汽车/嵌入式行业术语的
    跨语对齐不可靠。这些中文词在英文文档里根本没有字面出现——「刷写」对应英文
    flashing / RequestDownload（0x34 服务），「传输数据」对应 TransferData。

    后果：query 里这些词映射不到英文，向量检索只被 query 里的通用词（如「UDS」）
    主导，召回了含通用词最多、但语义无关的 chunk（实测：问「UDS刷写是什么」，
    Top1 是 `print(uds_message)` 代码片段，讲刷写的 RequestDownload 章节根本没进 Top3）。

两种扩展方式（本模块提供纯函数，供 Retriever 组合使用）：
    1. collect_expansions：只取出命中的英文扩展词串，供「向量融合」用——
       原 query 与扩展词**分别编码**再加权，扩展词权重可控、不被原 query 稀释。
    2. expand_query：把扩展词拼进 query 文本，供「BM25 关键词匹配」用——
       BM25 是词面匹配，英文词必须真的出现在查询文本里才能命中英文文档。

C++ 类比：
    相当于给查询关键字做一张「别名表」——查询时不只看原名，也看它的英文别名。
    类似 std::unordered_multimap<string, string>，一个中文键可以映射多个英文别名。

设计约束：
    1. 术语表从 config.yaml 读取（`retrieval.query_expansion.terms`），不硬编码——
       换语料时术语表会变，这跟「query 前缀跟模型走」是同一类"会变的东西"。
    2. 纯函数、无副作用：未命中任何术语时返回原样，不影响正常检索。
"""

from __future__ import annotations


def collect_expansions(query: str, terms: dict[str, str] | None) -> list[str]:
    """取出 query 里命中的英文扩展词（按 terms 的迭代顺序）。

    Args:
        query: 用户原始问题
        terms: {中文术语: 英文同义词（空格分隔）}；None 或空 dict 表示不扩展

    Returns:
        命中的英文扩展词列表；未命中任何术语时返回空列表。

    匹配规则：子串匹配（`zh in query`）。这样「UDS刷写是什么」能命中「刷写」，
    无需分词。代价是可能误命中，但术语表目前只收录中文行业专名，风险可控。
    """
    if not terms:
        return []
    return [en for zh, en in terms.items() if zh and zh in query]


def expand_query(query: str, terms: dict[str, str] | None) -> str:
    """把 query 里命中的中文术语，扩展成「原 query + 英文同义词」。

    与 collect_expansions 的区别：本函数返回拼接后的**完整查询文本**，
    供 BM25 关键词检索使用（英文词必须出现在查询文本里才能做词面匹配）。

    Args:
        query: 用户原始问题
        terms: {中文术语: 英文同义词（空格分隔）}；None 或空 dict 表示不扩展

    Returns:
        扩展后的 query；未命中任何术语时**原样返回** query（不产生副作用）。
    """
    additions = collect_expansions(query, terms)
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"

