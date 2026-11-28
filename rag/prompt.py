"""Prompt 构造。

单独抽成一个模块，是为了让它**可打印、可测试、可 diff**。

RAG 出问题时，八成出在"喂给模型的东西不对"，而不是模型本身。
所以 Prompt 必须是能原样打印出来的纯字符串构造，不夹带任何网络/IO 逻辑。
"""

from __future__ import annotations

from rag.types import Scored

SYSTEM_RULES = """你是一个严谨的问答助手。请只根据下面提供的【参考资料】回答用户的问题。

严格约束：
1. 只能使用【参考资料】中的信息，不要使用你自己的知识。
2. 如果资料中没有答案，直接回答"资料中没有提到"。不要编造，不要猜测。
3. 每个关键句末尾用 [1] [2] 这样的编号标注你引用了哪一条参考资料。
4. 用中文回答，简洁清晰，不要复述问题；除非用户明确要求其他语言。
5. 参考资料可能与问题的语言不一致（本语料含 UDS/Uptane 等英文文档与 AOSP 中文文档）。
   技术术语、命令、协议字段保留英文原文（如 "transfer data block"、"image bundle"），
   首次出现时可用括号附中文解释。"""

ANSWER_HEADER = "【回答】"


def build_prompt(question: str, results: list[Scored], max_chars: int = 400) -> str:
    """拼装完整 Prompt。

    Args:
        question: 用户问题
        results: 检索结果，编号 [1][2]... 与这里的顺序一一对应
        max_chars: 每条参考资料的最大字符数。
                   截断是必要的：小块检索出的内容可能很长，
                   全塞进去会挤爆上下文窗口，也会让模型抓不住重点。
    """
    if not results:
        context = "（没有检索到任何相关资料）"
    else:
        blocks = []
        for i, r in enumerate(results, start=1):
            c = r.chunk
            text = c.text.strip()
            if len(text) > max_chars:
                text = text[:max_chars] + "…"
            blocks.append(f"[{i}]（来源：{c.doc_id} · 字符 {c.start_char}-{c.end_char}）\n{text}")
        context = "\n\n".join(blocks)

    return (
        f"{SYSTEM_RULES}\n\n"
        f"【参考资料】\n{context}\n\n"
        f"【用户问题】\n{question}\n\n"
        f"{ANSWER_HEADER}\n"
    )
