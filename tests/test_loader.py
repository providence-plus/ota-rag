"""loader front matter 解析的单元测试（V2 新增）。

覆盖：正常解析、无 front matter 的 V1 兼容、坏头容错、正文剥离干净。
"""

from __future__ import annotations

from rag.loader import parse_front_matter

GOOD = """---
source_id: OTA003
title: RAUC
category: OTA_SOP
language: en
---

# RAUC Documentation

Bootloader update tool.
"""

def test_parse_extracts_metadata():
    meta, body = parse_front_matter(GOOD)
    assert meta["source_id"] == "OTA003"
    assert meta["category"] == "OTA_SOP"
    assert meta["language"] == "en"

def test_parse_strips_header_from_body():
    _, body = parse_front_matter(GOOD)
    assert "source_id" not in body
    assert body.startswith("# RAUC Documentation")

def test_no_front_matter_passthrough():
    text = "# 普通文档\n\nV1 时代的手写笔记。\n"
    meta, body = parse_front_matter(text)
    assert meta == {}
    assert body == text

def test_broken_yaml_falls_back_to_text():
    text = "---\n: : 坏的 yaml: [\n---\n正文还在。\n"
    meta, body = parse_front_matter(text)
    # 头坏了不硬报错，当普通文档处理
    assert meta == {}
    assert "正文还在" in body

def test_unclosed_front_matter_treated_as_text():
    # 只有开头 --- 没有闭合 ---：不算 front matter，整篇按正文
    text = "---\nsource_id: X\n没有闭合标记\n"
    meta, body = parse_front_matter(text)
    assert meta == {}
    assert body == text

def test_front_matter_limited_to_head():
    # 正文第 100 行才出现 ---：不会被误认为闭合标记
    text = "---\nlang: zh\n---\n" + "正文行\n" * 100 + "---\n尾部\n"
    meta, body = parse_front_matter(text)
    assert meta == {"lang": "zh"}
    assert "尾部" in body
