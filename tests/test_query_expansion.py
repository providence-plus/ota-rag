"""query 术语扩展的单元测试。

只测纯函数 expand_query 的行为，不加载模型、不碰索引——
这正是把扩展逻辑抽成纯函数的动机：核心规则可以脱离重资源单独断言。
"""

from rag.query_expansion import collect_expansions, expand_query

# 术语表样例：与 config.yaml 一致的「中文术语 → 英文同义词」结构
_TERMS = {
    "刷写": "RequestDownload flashing",
    "传输数据": "TransferData",
    "攻击向量": "attack vector",
}


def test_collect_命中单个术语_返回英文扩展词列表():
    assert collect_expansions("UDS刷写是什么", _TERMS) == ["RequestDownload flashing"]


def test_collect_命中多个术语_按表顺序返回():
    assert collect_expansions("刷写和传输数据", _TERMS) == ["RequestDownload flashing", "TransferData"]


def test_collect_未命中_返回空列表():
    assert collect_expansions("UDS 是什么", _TERMS) == []


def test_collect_terms为None_返回空列表():
    assert collect_expansions("UDS刷写", None) == []


def test_命中单个术语_追加英文同义词():
    # 「UDS刷写是什么」命中「刷写」，英文同义词追加到末尾（不替换原文）
    out = expand_query("UDS刷写是什么", _TERMS)
    assert out == "UDS刷写是什么 RequestDownload flashing"
    # 原文保留
    assert "UDS刷写是什么" in out


def test_命中多个术语_按表顺序追加():
    out = expand_query("刷写和传输数据有什么关系", _TERMS)
    # 按 _TERMS 的迭代顺序追加：刷写 → 传输数据（「攻击向量」未命中不追加）
    assert out == "刷写和传输数据有什么关系 RequestDownload flashing TransferData"


def test_未命中任何术语_原样返回():
    # 扩展必须零副作用：不含术语的问题原样返回，不能影响正常检索
    assert expand_query("UDS 是什么", _TERMS) == "UDS 是什么"


def test_terms为空dict_原样返回():
    assert expand_query("UDS刷写是什么", {}) == "UDS刷写是什么"


def test_terms为None_原样返回():
    # config 里关闭扩展时，pipeline 可能传 None，这里要能安全处理
    assert expand_query("UDS刷写是什么", None) == "UDS刷写是什么"


def test_子串匹配_命中查询中间位置的术语():
    # 术语出现在 query 中间也应命中（「什么是 UDS 刷写」）
    assert expand_query("什么是 UDS 刷写流程", _TERMS) == "什么是 UDS 刷写流程 RequestDownload flashing"


def test_不误伤_相似但不完全相同的词():
    # 「刷写」不命中「刷新」——子串匹配是「刷写」⊆「刷新」吗？不是，所以不该扩展
    assert expand_query("刷新页面", _TERMS) == "刷新页面"
