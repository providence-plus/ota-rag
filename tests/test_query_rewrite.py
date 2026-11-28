"""QueryRewriter 的单元测试。

用 fake generator（返回预设字符串）来测，不依赖真实 LLM：
rewrite 的核心是「prompt 拼装 + 语言守卫 + 失败降级」，全是纯逻辑，
用假 generator 就能确定性断言，不必每次跑 Ollama。
"""

from __future__ import annotations

import pytest

from rag.query_rewrite import QueryRewriter


class FakeGenerator:
    """按预设返回字符串的假 generator，并可选择性地抛异常。"""

    def __init__(self, output: str = "", raises: bool = False):
        self.output = output
        self.raises = raises
        self.prompts: list[str] = []  # 记录所有收到的 prompt，供断言

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if self.raises:
            raise RuntimeError("模拟 Ollama 连接失败")
        return self.output


def test_keywords模式_英文输出_原样返回():
    g = FakeGenerator("OTA regulations, regulatory standards")
    rw = QueryRewriter(g, mode="keywords")
    assert rw.rewrite("OTA法规有哪些") == "OTA regulations, regulatory standards"


def test_prompt包含原query():
    g = FakeGenerator("whatever")
    rw = QueryRewriter(g, mode="keywords")
    rw.rewrite("OTA法规有哪些")
    # prompt 里必须把用户 query 塞进去，否则模型不知道改写什么
    assert "OTA法规有哪些" in g.prompts[0]


def test_输出含中文_判定翻译失败_返回空串():
    # 模型回显了中文（没真正翻译），语言守卫应丢弃
    g = FakeGenerator("UDS刷写,刷写,UDS")
    rw = QueryRewriter(g, mode="keywords")
    assert rw.rewrite("UDS刷写是什么") == ""


def test_空输出_返回空串():
    g = FakeGenerator("")
    rw = QueryRewriter(g, mode="keywords")
    assert rw.rewrite("问题") == ""


def test_None输出_返回空串():
    g = FakeGenerator(None)
    rw = QueryRewriter(g, mode="keywords")
    assert rw.rewrite("问题") == ""


def test_generator抛异常_降级返回空串():
    g = FakeGenerator(raises=True)
    rw = QueryRewriter(g, mode="keywords")
    # 关键：rewrite 失败绝不能把异常抛给调用方，要静默降级
    assert rw.rewrite("问题") == ""


def test_未知模式_构造时报错():
    g = FakeGenerator("x")
    with pytest.raises(ValueError):
        QueryRewriter(g, mode="不存在的模式")


def test_三种模式_prompt各不相同():
    g = FakeGenerator("x")
    prompts = {}
    for mode in ["keywords", "translate", "hyde"]:
        rw = QueryRewriter(g, mode=mode)
        rw.rewrite("OTA法规")
        prompts[mode] = g.prompts[-1]
    # 三种模式拼出的 prompt 应互不相同（否则 mode 形同虚设）
    assert len({prompts["keywords"], prompts["translate"], prompts["hyde"]}) == 3
