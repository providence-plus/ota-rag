# RAG 第一版 · 设计文档

> 状态：待确认 → 确认后进入实施
> 方法论：superpowers Phase 1-2（Brainstorming → Design）
> 配套文档：`docs/技术选型对比.md`（选型依据）、`plan.md`（分步实施与验收）

---

## 1. 需求与目标

**一句话需求**：用户提一个问题 → 从本地文档里找到相关片段 → 交给 LLM 组织语言 → 输出带来源引用的答案。

**第一版的真实目标（按优先级排序）**

1. **跑通完整链路**：离线建索引 + 在线问答，两条流水线端到端可用
2. **搞懂每一环在干什么**：这是学习项目，代码可读性和原理透明度和"能用"同等重要
3. **建立可衡量的基线**：有一个小评测集，能客观回答"检索到底准不准"
4. 沉淀成简历/面试可讲的项目

---

## 2. 范围界定（YAGNI）

### 2.1 第一版做

| 模块 | 内容 |
|---|---|
| 文档输入 | `data/source` 下的 `.md` / `.txt`，UTF-8，递归扫描 |
| 切分 | 定长 + 重叠，优先在段落/句子边界断开 |
| 向量化 | 本地 `BAAI/bge-small-zh-v1.5`，d=512，L2 归一化 |
| 向量库 | FAISS `IndexFlatIP`（精确检索）+ NumPy 版教学实现 |
| 检索 | 单路向量召回 Top-K |
| 生成 | 本地 Ollama `qwen2.5:7b-instruct`；保留 Echo 模式（不生成，只看检索结果） |
| 交互 | CLI：`python -m rag index` / `python -m rag ask "..."` |
| 溯源 | 每个 chunk 记录来源文件 + 字符偏移，答案带 `[1][2]` 引用 |
| 评测 | 15 条手工 Q&A，指标 Recall@3 / MRR |

### 2.2 第一版明确不做

rerank 重排、query 改写 / HyDE、BM25 混合召回、Multi-Query、Agent / 工具调用、
Web UI、数据库、增量索引、多模态、多轮对话记忆、流式输出、PDF/Word 解析、
分布式、异步、缓存层。

> [!note] 为什么砍这些
> 每一条单独拿出来都能吃掉一整天，而且都会掩盖"检索到底准不准"这个核心问题。
> 第一版的唯一任务是：**建立一条干净、可测量、可调试的基线**。
> 有了基线，加任何 trick 都能量化收益；没有基线，加了也不知道是变好还是变坏。

---

## 3. 技术栈（已确认）

| 层 | 选择 | 版本/型号 |
|---|---|---|
| 语言 | Python | 3.14.0（沿用现有 `.venv`，已核实 torch/faiss 有 cp314 wheel） |
| 深度学习框架 | PyTorch | 2.14.1（由 sentence-transformers 带入） |
| Embedding | sentence-transformers + `BAAI/bge-small-zh-v1.5` | d=512 |
| 向量库 | `faiss-cpu` `IndexFlatIP` + NumPy 教学实现 | 1.15.1 |
| LLM 推理 | 本地 Ollama，`qwen2.5:7b-instruct` | OpenAI 兼容接口 |
| LLM SDK | `openai`（Ollama / DeepSeek / 通义 全兼容） | — |
| CLI | 标准库 `argparse` | 不引入 click/typer |
| 测试 | `pytest` | — |
| 配置 | `config.yaml` + `pyyaml` | 不引入 pydantic |

**硬件**：RTX 5070 12GB。Embedding 推理占 <1GB，7B Q4 模型推理占 ~5GB，共 6GB，余量充足。

---

## 4. 架构设计

### 4.1 目录结构

```
personal-rag/
├── design.md                 # 本文档
├── plan.md                   # 分步实施计划与验收标准
├── requirements.txt
├── config.yaml               # 全部可调参数集中在此（切分大小、top_k、模型名、后端）
├── src/rag/
│   ├── __init__.py
│   ├── __main__.py           # CLI 入口：index / ask
│   ├── config.py             # 读 config.yaml -> dataclass；含路径解析
│   ├── types.py              # Document / Chunk / Scored / Answer 数据结构
│   ├── loader.py             # 扫描目录 -> List[Document]
│   ├── splitter.py           # Document -> List[Chunk]（带字符偏移）
│   ├── embedder.py           # sentence-transformers 封装（query 前缀 + 归一化）
│   ├── store_base.py         # VectorStore 接口定义（Protocol）
│   ├── store_numpy.py        # 教学版：30 行暴力检索
│   ├── store_faiss.py        # 生产版：FAISS IndexFlatIP
│   ├── retriever.py          # embedder + store -> Top-K Scored
│   ├── prompt.py             # Prompt 模板构造（可打印、可测试）
│   ├── generator.py          # EchoGenerator / OllamaGenerator / OpenAIGenerator
│   └── pipeline.py           # 串起 index() 与 ask()
├── data/
│   ├── source/               # 你的原始 md/txt 放这里
│   └── index/                # 落盘：vectors.faiss + metadata.json
├── eval/
│   ├── eval_set.jsonl        # 15 条 {q, must_terms, gold_source}
│   └── run_eval.py           # 输出 Recall@3 / MRR 与逐条明细
├── scripts/
│   └── smoke_env.py          # 环境冒烟：torch/CUDA/faiss 版本检查
└── tests/
    ├── test_splitter.py
    ├── test_embedder.py
    ├── test_store.py         # 重点：numpy 版与 faiss 版结果一致性
    └── test_pipeline.py      # 端到端冒烟
```

### 4.2 核心数据结构（`types.py`）

```python
@dataclass(frozen=True)
class Document:
    doc_id: str           # 相对路径，作为稳定标识
    source_path: str      # 绝对路径，便于打开
    text: str             # 全文

@dataclass(frozen=True)
class Chunk:
    chunk_id: int         # 全局自增；同时充当向量库内部 ID —— 这是 FAISS 与元数据之间的唯一纽带
    text: str
    doc_id: str
    start_char: int       # 在原文中的起止偏移，用于精确溯源
    end_char: int

@dataclass(frozen=True)
class Scored:
    chunk: Chunk
    score: float          # 内积（向量已归一化 => 即余弦相似度，范围 [-1, 1]）

@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Scored]
    prompt: str           # 原样保留完整 prompt，便于事后 diff 与调试
```

> [!important] 设计决策：`chunk_id` 就是向量库 ID
> FAISS 只返回整数 ID，不返回任何元数据。所以我们让 `chunk_id` 从 0 开始自增，
> 并且**保证 `metadata.json` 里的列表顺序与 FAISS 中向量的插入顺序严格一致**。
> 于是 `chunks[faiss_id]` 就是对应关系。这条约定必须写进注释，否则以后加增量索引会炸。

### 4.3 接口抽象（两个 Protocol）

```python
class VectorStore(Protocol):
    dim: int
    def add(self, vectors: np.ndarray) -> None: ...
    def search(self, query_vec: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]: ...
    def save(self, dir_: Path) -> None: ...
    def load(self, dir_: Path) -> None: ...

class Generator(Protocol):
    def generate(self, prompt: str) -> str: ...
```

> [!note] C++ 类比
> Python 的 `Protocol` 就是**编译期模板的运行时版本**：不要求继承，只要求"有这些方法"（duck typing）。
> 等价于 C++20 的 `concept`，或者你熟悉的纯虚基类，只是不需要显式 `virtual` 和继承声明。
> 好处：`store_numpy` 和 `store_faiss` 没有任何共同父类，但 `pipeline.py` 能无差别地用它们。

### 4.4 数据流

**离线索引（`rag index`）**

```
data/source/*.md/txt
  → loader.load_dir()        List[Document]
  → splitter.split()         List[Chunk]        （记录 start_char/end_char）
  → embedder.encode_doc()    np.ndarray (M,512) （已 L2 归一化）
  → store.add()              灌入向量库
  → store.save() + json      落盘 data/index/
```

**在线问答（`rag ask`）**

```
query 字符串
  → embedder.encode_query()  加 bge 前缀 + 归一化 -> (512,)
  → store.search(q, k)       (scores, ids)
  → metadata[ids]            -> List[Scored]（取回文本与来源）
  → prompt.build()           拼装带 [1][2] 编号的 Prompt
  → generator.generate()     -> 答案字符串
  → 打印 答案 + 引用清单（来源文件、行/字符区间、相似度分数）
```

### 4.5 三个关键设计决策及理由

**决策 1：向量必须先 L2 归一化，索引用 `IndexFlatIP`**

归一化后 `cos(a,b) = a·b`，内积索引才等价于余弦相似度。
若不归一化就用 IP，长向量会系统性占优，检索质量崩坏且极难排查。
`embedder` 会在返回前断言 `np.linalg.norm(vec) ≈ 1.0`（容差 1e-5），把错误挡在源头。

**决策 2：bge 的 query 指令前缀写在配置里，不硬编码**

`bge-small-zh-v1.5` 训练时约定：短 query 前加 `"为这个句子生成表示以用于检索相关文章："`，
被检索的文档侧**不加**。加错或漏加会明显掉点。
放配置里是因为：换模型时约定会变（有的模型不需要前缀），配置化能避免改代码。

**决策 3：先写 NumPy 版，再写 FAISS 版，两者结果必须一致**

学习顺序上，"先搞懂再上工业库"比"直接上工业库"记得牢得多。
工程上，两个独立实现互为交叉验证，**一致性测试本身就是一条硬性验收标准**。
成本约 30 行。

---

## 5. 评测方法（怎么衡量"已经实现"）

这是第一版最容易被忽略、但最重要的部分。**没有评测，你无法区分"跑通了"和"跑对了"。**

### 5.1 评测集

`eval/eval_set.jsonl`，15 条，每条格式：

```json
{"q": "FAISS 的 IndexFlatIP 里的 IP 指什么？",
 "gold_source": "faiss笔记.md",
 "must_terms": ["内积", "归一化"]}
```

**构造要求**：

- 覆盖 3~5 个不同源文件，避免全部来自同一篇
- 至少 3 条是**用文档里的原句改写的问法**（考察语义匹配）
- 至少 3 条是**关键词型/专有名词型**问题（考察向量检索的弱点，预期会丢分，这是真实基线的一部分）
- 至少 2 条是**文档里根本没有答案**的问题（考察拒答能力，防止幻觉）

### 5.2 指标

| 指标 | 定义 | 第一版目标 |
|---|---|---|
| **Recall@3** | `gold_source` 是否出现在 Top-3 的来源中 | **≥ 0.80**（15 条里至少 12 条命中） |
| MRR@3 | `1 / rank(gold_source)`，未命中记 0 | ≥ 0.60 |
| 拒答准确率 | 2 条无答案问题上，是否老实说"没提到" | 2/2 |
| 人工复核 | 答案是否包含 `must_terms`、有无明显幻觉 | 全量人工看一遍 |

> [!tip] 为什么不用 RAGAS 之类的自动评测框架
> RAGAS 需要额外接一个 LLM 当裁判，第一版引入它会：(1) 增加依赖；(2) 评测结果本身受裁判模型影响，不可控；
> (3) 你还没建立起对"好答案"的直觉。第一版用**人工标注 + 简单指标**，先建立直觉，第二版再上自动评测。

### 5.3 三层验收（每一层都要过）

1. **单元层**：`pytest` 全绿，覆盖切分、向量化、存储一致性
2. **端到端层**：从空目录开始，两条命令能出答案
3. **质量层**：评测集 Recall@3 ≥ 0.80，且逐条明细能人工复核

只有第 1、2 层过而第 3 层不过，叫"**跑通了但没跑对**"——这是 RAG 项目最常见的假完成状态。

---

## 6. 风险与已知问题

| 风险 | 影响 | 应对 |
|---|---|---|
| torch 2.14 的 Windows wheel 是否支持 RTX 5070 (sm_120) | GPU 不可用 | S0 先跑冒烟测试；bge-small 在 CPU 上跑几千 chunk 只要几十秒，第一版无感 |
| HuggingFace 模型下载慢/失败 | S3 卡住 | 配置 `HF_ENDPOINT=https://hf-mirror.com`；或手动下载模型放本地目录 |
| 向量检索对专有名词/型号不敏感 | Recall 上不去 | 这是向量检索的固有弱点，第一版如实记录基线；第二版加 BM25 混合召回 |
| 7B 模型不严格遵守引用格式 | 答案没有 `[1]` | Prompt 里给 few-shot 示例；仍不行则降级为"答案 + 单独列出引用来源" |
| `config.yaml` 路径在 Windows 上的斜杠 | 找不到文件 | 全程用 `pathlib.Path`，禁止字符串拼接路径 |
| 切分把表格/代码块切断 | 检索到半截内容 | 第一版已知缺陷，记录；第二版做结构化切分 |

---

## 7. 待确认

- [ ] 评测集用的文档：是你已有的资料，还是我先造 3~5 篇示例 md 供你跑通？
- [ ] `data/source` 里的资料是否涉敏？（决定是否需要强调离线方案，目前选 Ollama 已规避）
