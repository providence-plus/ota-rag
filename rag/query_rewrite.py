"""Query 重写：用 LLM 把中文 query 改写成更利于检索英文语料的英文文本。

背景（为什么需要这一层，以及为什么不是纯 HyDE）：
    语料是中英混合，大量答案是英文文档（UN R156、Uptane、NXP 白皮书）。
    中文 query 里的行业术语（法规、刷写、安全风险…）在 bge-m3 上的跨语对齐不可靠，
    导致检索只被 query 里的高频通用词（OTA/UDS）主导，召回无关 chunk。

    这一层用本地 LLM 把 query 改写成英文，再与原 query 向量融合。关键经验（实测得出）：
    **不要用「HyDE 生成假设答案」**。领域专名语料上，通用 7B 模型会"幻觉"出语料里
    根本没有的东西——实测问「OTA法规有哪些」，qwen2.5:7b 生成了 FCC / E-Mark / ECE R10
    （我们语料是 UN R156），向量反而漂向无关内容。

    更可靠的改写是「关键词提取 + 翻译」：让 LLM 只从 query 里**提炼**关键术语并译成
    英文（有据可依，不凭空编答案）。实测「OTA法规」提取出 "regulations / regulatory
    standards"，恰好命中 R156 的 "This Regulation applies to" 章节。

C++ 类比：
    相当于查询前的"预处理函数"。原 query 是一个 std::string，经过 QueryRewriter 后
    得到另一个英文 std::string，两者分别 encode 再按权重相加——类似把两个特征向量
    做加权融合。

设计约束：
    1. **失败必须静默降级**：LLM 没跑 / 超时 / 返回空，一律返回空串。调用方看到
       空串就当"没重写"，走原始 query 检索，绝不因 rewrite 失败而让整个问答报错。
    2. 依赖注入：构造时传一个 generator（复用 rag/generator.py 的接口），不自己 new，
       这样测试时能塞 fake generator，正式环境复用 Ollama 的常驻连接。
    3. mode 可配：keywords（默认）/ translate / hyde，换语料时按需选。
"""

from __future__ import annotations

import re
from typing import Protocol


class _Generator(Protocol):
    """QueryRewriter 只依赖这一个方法，与 rag.generator.Generator 接口一致。"""

    def generate(self, prompt: str) -> str: ...


# 中日韩统一表意文字区间。用来判断 rewrite 输出是否「真正译成了英文」：
# 三个模式的 prompt 都要求只输出英文，若输出里仍有中文，说明模型没执行翻译、
# 只是回显了原 query（实测「UDS刷写是什么」被回显成 "UDS刷写,刷写,UDS"），
# 这种输出非但无用，还会把原 query 的高频词再强化一遍，必须丢弃。
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


# 各模式的 Prompt 模板。都强调「只输出结果、不要解释」，避免 LLM 加戏污染检索词。
_PROMPTS = {
    # 关键词提取+翻译：最稳，有据可依（从 query 提炼，不编答案）
    "keywords": (
        "Extract the key technical terms from the following question and translate "
        "them into English. Output ONLY comma-separated English keywords, no sentences, "
        "no explanation.\nQuestion: {query}"
    ),
    # 整句翻译：简单，但对「OTA法规」这类高频词主导的 query 帮助有限
    "translate": (
        "Translate the following question into English. Output ONLY the English "
        "translation, no explanation.\nQuestion: {query}"
    ),
    # HyDE（假设答案）：通用性强但易幻觉，领域专名语料慎用（详见模块 docstring）
    "hyde": (
        "Write a short factual English paragraph (2-3 sentences) answering the question "
        "below, as if it were an excerpt from an automotive OTA / software update "
        "engineering document. Output ONLY the paragraph.\nQuestion: {query}"
    ),
}


class QueryRewriter:
    """用 LLM 把 query 改写成英文文本。失败时返回空串（静默降级）。"""

    def __init__(self, generator: _Generator, mode: str = "keywords"):
        if mode not in _PROMPTS:
            raise ValueError(f"未知的 query 重写模式：{mode}（可选：{', '.join(_PROMPTS)}）")
        self._generator = generator
        self._mode = mode

    def rewrite(self, query: str) -> str:
        """把 query 改写成英文文本；任何失败或「没真正译成英文」都返回空串。

        空串是「没有重写」的信号，调用方据此跳过融合、走原始 query 检索。
        除了异常降级，还加一层语言守卫：输出里仍含中文 → 视为翻译失败丢弃。
        """
        try:
            prompt = _PROMPTS[self._mode].format(query=query)
            out = self._generator.generate(prompt)
        except Exception:  # noqa: BLE001 - 网络/连接/超时都降级，不能让 rewrite 拖垮问答
            return ""
        out = (out or "").strip()
        if not out:
            return ""
        if _CJK.search(out):
            return ""  # 模型回显了中文、没翻译，视为失败
        return out
