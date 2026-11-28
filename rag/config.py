"""配置加载：把 config.yaml 读成一组不可变的 dataclass。

设计要点：
1. 项目根目录由 __file__ 反推，而不是靠"当前工作目录"。
   这样无论你在哪个目录下执行 python -m rag，路径解析都正确。
2. 所有相对路径统一转成绝对路径，并且强制使用 pathlib。
   Windows 的反斜杠和盘符是经典坑，字符串拼接路径迟早出事。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# config.py 位于 <项目根>/rag/config.py，所以 parents[1] 就是项目根。
# 注意：如果以后把包挪到 src/rag/ 下，这里要改成 parents[2]。
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    source_dir: Path
    index_dir: Path


@dataclass(frozen=True)
class SplitterConfig:
    # V2 起 chunk_size / overlap 的计量单位是「token 估算数」而非字符数
    # （估算规则见 rag/splitter.py::estimate_tokens）
    chunk_size: int
    overlap: int


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str
    dim: int
    device: str
    batch_size: int
    query_prefix: str
    normalize: bool


@dataclass(frozen=True)
class HybridConfig:
    """混合召回（向量 + BM25）配置。"""

    enabled: bool
    alpha: float        # 向量分数权重，取值范围 [0,1]。BM25 权重 = 1 - alpha
    k1: float           # BM25 词频饱和参数
    b: float            # BM25 长度归一化参数
    recall_k: int       # 融合前每路各取多少条。必须 >= top_k，否则融合没意义


@dataclass(frozen=True)
class QueryExpansionConfig:
    """query 术语扩展配置（把中文行业术语扩展成英文同义词，见 rag/query_expansion.py）。"""

    enabled: bool
    weight: float          # 扩展词向量的融合权重 λ：融合向量 = normalize(原query向量 + λ·扩展词向量)
    terms: dict[str, str]   # {中文术语: 英文同义词（空格分隔）}


@dataclass(frozen=True)
class QueryRewriteConfig:
    """query LLM 重写配置（把中文 query 改写成英文，见 rag/query_rewrite.py）。"""

    enabled: bool
    mode: str              # keywords（关键词提取+翻译，推荐）| translate | hyde
    weight: float          # 重写文本向量的融合权重：融合向量 = normalize(原query向量 + λ·重写向量)


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int
    store: str
    hybrid: HybridConfig
    query_expansion: QueryExpansionConfig
    query_rewrite: QueryRewriteConfig


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    model: str
    temperature: float


@dataclass(frozen=True)
class OpenAIConfig:
    base_url: str
    model: str
    api_key_env: str


@dataclass(frozen=True)
class GenerationConfig:
    backend: str
    ollama: OllamaConfig
    openai: OpenAIConfig


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    splitter: SplitterConfig
    embedding: EmbeddingConfig
    retrieval: RetrievalConfig
    generation: GenerationConfig


def _resolve(raw: str) -> Path:
    """把配置里的路径字符串解析成绝对路径。

    相对路径以 PROJECT_ROOT 为基准；已经是绝对路径的原样保留。
    """
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    """取一个必填字段，缺失时给出清晰的报错而不是 KeyError 糊脸。

    C++ 类比：相当于在访问 map 之前先做一次 contains 检查。
    Python 里 dict[key] 找不到会抛 KeyError，信息不够友好。
    """
    if key not in mapping:
        raise KeyError(f"配置文件缺少必填项：{where}.{key}")
    return mapping[key]


def load_config(path: str | Path | None = None) -> Config:
    """读取配置文件并返回强类型的 Config 对象。

    Args:
        path: 配置文件路径，默认取项目根的 config.yaml

    Returns:
        Config: 全部字段已解析完毕的配置对象
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"找不到配置文件：{cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    p = _require(raw, "paths", "根")
    s = _require(raw, "splitter", "根")
    e = _require(raw, "embedding", "根")
    r = _require(raw, "retrieval", "根")
    g = _require(raw, "generation", "根")
    h = r.get("hybrid", {})  # 可选段：缺省时退化为纯向量检索
    qe = r.get("query_expansion", {})  # 可选段：缺省时关闭术语扩展
    qr = r.get("query_rewrite", {})    # 可选段：缺省时关闭 LLM query 重写

    return Config(
        paths=PathsConfig(
            source_dir=_resolve(_require(p, "source_dir", "paths")),
            index_dir=_resolve(_require(p, "index_dir", "paths")),
        ),
        splitter=SplitterConfig(
            chunk_size=int(_require(s, "chunk_size", "splitter")),
            overlap=int(_require(s, "overlap", "splitter")),
        ),
        embedding=EmbeddingConfig(
            model_name=str(_require(e, "model_name", "embedding")),
            dim=int(_require(e, "dim", "embedding")),
            device=str(_require(e, "device", "embedding")),
            batch_size=int(_require(e, "batch_size", "embedding")),
            query_prefix=str(_require(e, "query_prefix", "embedding")),
            normalize=bool(_require(e, "normalize", "embedding")),
        ),
        retrieval=RetrievalConfig(
            top_k=int(_require(r, "top_k", "retrieval")),
            store=str(_require(r, "store", "retrieval")),
            hybrid=HybridConfig(
                enabled=bool(h.get("enabled", False)),
                alpha=float(h.get("alpha", 0.6)),
                k1=float(h.get("k1", 1.2)),
                b=float(h.get("b", 0.75)),
                recall_k=int(h.get("recall_k", 20)),
            ),
            query_expansion=QueryExpansionConfig(
                enabled=bool(qe.get("enabled", False)),
                weight=float(qe.get("weight", 1.0)),
                # YAML 会把中文 key 原样读成 str，这里直接透传，确保中文术语不被改写
                terms={str(k): str(v) for k, v in qe.get("terms", {}).items()},
            ),
            query_rewrite=QueryRewriteConfig(
                enabled=bool(qr.get("enabled", False)),
                mode=str(qr.get("mode", "keywords")),
                weight=float(qr.get("weight", 1.0)),
            ),
        ),
        generation=GenerationConfig(
            backend=str(_require(g, "backend", "generation")),
            ollama=OllamaConfig(
                base_url=str(g["ollama"]["base_url"]),
                model=str(g["ollama"]["model"]),
                temperature=float(g["ollama"]["temperature"]),
            ),
            openai=OpenAIConfig(
                base_url=str(g["openai"]["base_url"]),
                model=str(g["openai"]["model"]),
                api_key_env=str(g["openai"]["api_key_env"]),
            ),
        ),
    )
