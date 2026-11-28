"""Prompt 构造测试（P5 新增）。

覆盖四类回归用例，对应 P5 的验证要求：
    1. 中文问英文资料：术语保留英文原文、回答用中文
    2. 英文问中文资料（AOSP 场景）：中文原文保留、回答仍用中文
    3. 拒答：保留「资料中没有提到」约束 + 空结果空态上下文
    4. 引用标注：保留 [1][2] 编号 + 来源标注规则

设计说明：prompt.py 是纯字符串构造（不碰网络/IO），所以测试直接断言
生成字符串的内容——这也是它被单独抽成模块的目的：可打印、可测试、可 diff。
"""

from __future__ import annotations

from rag.prompt import SYSTEM_RULES, build_prompt
from rag.types import Chunk, Scored


def _chunk(text: str, chunk_id: int = 0, doc_id: str = "doc.md") -> Chunk:
    """构造一个最小 Chunk，只填测试关心的字段。"""
    return Chunk(chunk_id=chunk_id, text=text, doc_id=doc_id, start_char=0, end_char=len(text))


def _scored(text: str, chunk_id: int = 0) -> Scored:
    return Scored(chunk=_chunk(text, chunk_id), score=0.8)


# ---------------------------------------------------------------------------
# 1. 跨语言规则的存在性（规则本身要能落到 prompt 里）
# ---------------------------------------------------------------------------
def test_规则默认用中文回答_但留语言逃生口():
    # 默认中文，但允许用户明确要求其他语言时切换，避免把需求卡死
    assert "用中文回答" in SYSTEM_RULES
    assert "除非用户明确要求其他语言" in SYSTEM_RULES


def test_规则要求术语保留英文原文():
    assert "保留英文原文" in SYSTEM_RULES


def test_规则保留引用标注约定():
    # P5 明确要求：引用标注规则不变
    assert "[1] [2]" in SYSTEM_RULES


def test_规则保留拒答约束():
    assert "资料中没有提到" in SYSTEM_RULES


# ---------------------------------------------------------------------------
# 2. 中文问英文资料
# ---------------------------------------------------------------------------
def test_中文问英文资料_英文术语原样保留在参考资料里():
    en_chunk = "The transfer data block is identified by a service identifier (SID)."
    prompt = build_prompt("传输数据块的服务号是什么？", [_scored(en_chunk)])
    # 英文术语原样进 prompt，交给模型翻译，不被预处理吞掉
    assert "transfer data block" in prompt
    assert "service identifier" in prompt
    # 参考资料带了编号标注
    assert "[1]" in prompt


def test_中文问英文资料_完整prompt包含系统规则():
    prompt = build_prompt("问题", [_scored("some english text")])
    assert SYSTEM_RULES in prompt


# ---------------------------------------------------------------------------
# 3. 英文问中文资料（AOSP 场景）
# ---------------------------------------------------------------------------
def test_英文问中文资料_中文原文保留且规则要求中文回答():
    zh_chunk = "OTA 更新通过无线网络将新的系统镜像推送到设备。"
    prompt = build_prompt("What is OTA update?", [_scored(zh_chunk)])
    # 中文原文原样进 prompt
    assert "OTA 更新" in prompt
    # 规则含术语保留英文原文（P5 的核心新增价值，而非重复的语言约束）
    assert "保留英文原文" in prompt


# ---------------------------------------------------------------------------
# 4. 拒答
# ---------------------------------------------------------------------------
def test_空结果时给出明确空态上下文():
    prompt = build_prompt("一个语料里肯定没有的问题", [])
    assert "没有检索到任何相关资料" in prompt


# ---------------------------------------------------------------------------
# 5. 引用标注
# ---------------------------------------------------------------------------
def test_引用标注编号与来源():
    results = [
        _scored("第一条资料", chunk_id=0),
        _scored("第二条资料", chunk_id=1),
    ]
    prompt = build_prompt("问题", results)
    assert "[1]" in prompt
    assert "[2]" in prompt
    # 来源标注格式：来源 + 字符区间
    assert "来源" in prompt
    assert "字符" in prompt


def test_引用标注编号连续无缺号():
    results = [_scored(f"资料{i}", chunk_id=i) for i in range(3)]
    prompt = build_prompt("问题", results)
    assert "[1]" in prompt and "[2]" in prompt and "[3]" in prompt
    assert "[4]" not in prompt  # 不多出编号


def test_参考资料截断不影响编号():
    # max_chars 截断只作用于正文，不作用于编号行
    long_text = "内容" * 500
    prompt = build_prompt("问题", [_scored(long_text)], max_chars=100)
    assert "[1]" in prompt
    assert "…" in prompt  # 截断标记
