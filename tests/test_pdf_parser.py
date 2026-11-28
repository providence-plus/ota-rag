"""pdf_parser 的单元测试。

策略：清洗与守卫是纯函数，用构造的字符串测（快、稳定、不依赖文件）；
extract_pdf 的集成测试标记为 skipif——本机没有对应 PDF 时跳过。
"""

from __future__ import annotations

import pytest

from rag.pdf_parser import clean_markdown, word_count

# ── word_count：中英混合的统一度量衡 ──────────────────────────────

def test_word_count_english():
    assert word_count("RAUC bundle update") == 3

def test_word_count_chinese():
    assert word_count("汽车远程升级") == 6

def test_word_count_mixed():
    # 3 个英文词 + 4 个中文字
    assert word_count("OTA 升级流程 update flow") == 7

def test_word_count_ignores_punctuation_and_dots():
    # 数字、点线、标点都不在口径里，只有 Overview 一个词
    assert word_count("1. Overview ............ 2") == 1

def test_word_count_empty():
    assert word_count("") == 0
    assert word_count("………") == 0

# ── clean_markdown：目录假表格清洗 ──────────────────────────────

REAL_TABLE = """|**[RFC2119]**|Bradner, S., "Key words for use in RFCs"|
|---|---|
|**[TAP-3]**|Kuppusamy, T., "The Update Framework"|
"""

TOC_TABLE = """|Over-The-Air (OTA) updates for cars ................ 1|
|---|
|Overview of Update Flow ............................ 1|
|Update Process for Microcontroller ECU ............. 2|
"""

def test_clean_removes_toc_table():
    md = "# Title\n\n" + TOC_TABLE + "\nBody text here."
    out = clean_markdown(md)
    assert "Over-The-Air" not in out
    assert "Body text here" in out
    assert "# Title" in out

def test_clean_keeps_real_table():
    out = clean_markdown(REAL_TABLE)
    assert "[RFC2119]" in out
    assert "[TAP-3]" in out

def test_clean_strips_u_tags():
    out = clean_markdown("### **<u>MCU Features:</u>**\n")
    assert "<u>" not in out and "</u>" not in out
    assert "MCU Features" in out

def test_clean_collapses_blank_lines():
    out = clean_markdown("a\n\n\n\n\nb\n")
    assert "\n\n\n" not in out
    assert "a\n\nb" in out

def test_clean_plain_text_untouched():
    text = "普通正文，没有表格。\n第二行。\n"
    assert clean_markdown(text) == text

# ── extract_pdf：集成测试（依赖本机真实文件）────────────────────

NXP_PDF = r"C:\Users\16678\Downloads\Documents\Making-Full-Vehicle-OTA-Updates-Reality-WP.pdf"

@pytest.mark.skipif(
    not __import__("pathlib").Path(NXP_PDF).exists(),
    reason="本机没有 NXP 白皮书，跳过集成测试",
)
def test_extract_nxp_real_pdf():
    from rag.pdf_parser import extract_pdf
    r = extract_pdf(NXP_PDF)
    assert r.pages == 18
    assert r.ok  # 守卫：词数保留率 >= 95%
    assert "OTA" in r.markdown
    # 目录假表格应已被清除
    assert "Over-The-Air (OTA) updates for cars ...." not in r.markdown
