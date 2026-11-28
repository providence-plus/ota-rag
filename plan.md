# RAG 第一版 · 实施计划与验收标准

> 配套：`design.md`（架构设计）、`docs/技术选型对比.md`（选型依据）
> 每一步统一回答四个问题：**实现了什么 / 如何验证 / 产出物 / 还存在哪些问题**
> 代码约定：关键行加中文注释（不是逐行翻译），涉及原理处标注 C++ 类比

---

## 总览

| 步骤 | 内容 | 依赖前序 | 产出物 |
|---|---|---|---|
| S0 | 环境准备与依赖安装 | — | `requirements.txt`, `scripts/smoke_env.py` |
| S1 | 项目骨架：配置 + 数据结构 + CLI | S0 | `config.yaml`, `types.py`, `config.py`, `__main__.py` |
| S2 | 文档加载 + 切分 | S1 | `loader.py`, `splitter.py`, `tests/test_splitter.py` |
| S3 | 向量化（Embedding） | S2 | `embedder.py`, `tests/test_embedder.py` |
| S4 | 向量库：NumPy 版 → FAISS 版 | S3 | `store_base.py`, `store_numpy.py`, `store_faiss.py`, `tests/test_store.py` |
| S5 | 索引落盘：`rag index` 命令 | S4 | `pipeline.py`, `data/index/` |
| S6 | 检索 + Echo 问答：`rag ask --echo` | S5 | `retriever.py` |
| S7 | 生成层：Prompt + Ollama | S6 | `prompt.py`, `generator.py` |
| S8 | 评测集与指标 | S7 | `eval/eval_set.jsonl`, `eval/run_eval.py` |

**每个步骤完成后我会给你一份「本步小结」：实现了什么 / 怎么验证的 / 还有什么问题。你确认后再进下一步。**

---

## S0 · 环境准备与依赖安装

### 实现了什么

安装全部依赖，并**用一次冒烟测试确认 GPU 到底能不能用**（不靠猜）。

### 产出物

- `requirements.txt`

```txt
sentence-transformers>=6.0
faiss-cpu>=1.15
numpy>=2.0
pyyaml>=6.0
openai>=1.50
pytest>=8.0
tqdm>=4.66
```

- `scripts/smoke_env.py` —— 打印关键版本与 CUDA 可用性

### 操作

```bash
cd E:/AIProjects/personal-rag
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/smoke_env.py
```

若 HuggingFace 下载慢，先设镜像（Windows bash）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### 如何验证 ✅

`smoke_env.py` 输出必须全部为 PASS：

- `torch.__version__` 正常打印
- `torch.cuda.is_available()` → 期望 True；**若为 False 也不算失败**，记录为已知问题并确认 CPU 路径可用
- `import faiss; faiss.__version__` 正常
- `numpy` 版本 ≥ 2.0
- `import sentence_transformers` 正常

### 还存在哪些问题

- torch 2.14 的 Windows wheel 捆绑的 CUDA 版本是否兼容 RTX 5070（sm_120），此处揭晓
- 若 GPU 不可用：bge-small-zh 在 CPU 上跑几千 chunk 约几十秒，第一版可接受
- `faiss-cpu` 只支持 CPU 索引；第一版规模不需要 GPU 索引

---

## S1 · 项目骨架：配置 + 数据结构 + CLI

### 实现了什么

- `types.py`：定义 `Document / Chunk / Scored / Answer` 四个 dataclass（结构见 `design.md` 4.2）
- `config.py`：读 `config.yaml` → dataclass，路径统一用 `pathlib` 解析为绝对路径
- `__main__.py`：`argparse` 搭出 `index` / `ask` 两个子命令骨架（先只打印参数）
- `config.yaml`：全部可调参数集中管理

### 产出物

- `config.yaml`

```yaml
paths:
  source_dir: data/source
  index_dir: data/index

splitter:
  chunk_size: 500        # 中文字符数
  overlap: 80

embedding:
  model_name: BAAI/bge-small-zh-v1.5
  dim: 512
  device: auto           # auto | cuda | cpu
  batch_size: 32
  query_prefix: "为这个句子生成表示以用于检索相关文章："   # bge 系列专用；文档侧不加
  normalize: true

retrieval:
  top_k: 3
  store: faiss           # faiss | numpy

generation:
  backend: echo          # echo | ollama | openai（S7 改为 ollama）
  ollama:
    base_url: http://localhost:11434/v1
    model: qwen2.5:7b-instruct
    temperature: 0.2
  openai:
    base_url: https://api.deepseek.com/v1
    model: deepseek-chat
    api_key_env: DEEPSEEK_API_KEY
```

- `src/rag/types.py`, `src/rag/config.py`, `src/rag/__main__.py`

### 如何验证 ✅

```bash
.venv/Scripts/python.exe -m rag --help          # 必须正常打印帮助
.venv/Scripts/python.exe -m rag index --help    # 必须正常
.venv/Scripts/python.exe -c "from rag.config import load_config; c=load_config(); print(c.embedding.model_name, c.paths.source_dir)"
```

断言：

- `load_config()` 返回的 `source_dir` 是**绝对路径**且指向真实存在的 `data/source`
- 改 `config.yaml` 里的 `top_k`，程序读到的值跟着变（证明配置真的生效，不是硬编码）

### 还存在哪些问题

- 尚未做配置项的合法性校验（例如 `overlap >= chunk_size` 会静默出错），后续按需补
- Windows 路径分隔符问题已在 S1 用 `pathlib` 根治

---

## S2 · 文档加载 + 切分

### 实现了什么

- `loader.load_dir()`：递归扫描 `data/source`，读 `.md` / `.txt`（UTF-8），返回 `List[Document]`
- `splitter.split()`：把 `Document` 切成 `List[Chunk]`
  - 策略：先按空行分段 → 段内按句号/换行切句 → 贪心合并到 ≤ `chunk_size` → 段间保留 `overlap` 个字符
  - 每个 `Chunk` 记录 `doc_id / start_char / end_char`，保证可精确溯源

### 产出物

- `src/rag/loader.py`, `src/rag/splitter.py`, `tests/test_splitter.py`

### 如何验证 ✅

```bash
.venv/Scripts/python.exe -m pytest tests/test_splitter.py -v
```

必过断言：

1. **长度约束**：所有 `len(chunk.text) <= chunk_size`
2. **重叠生效**：相邻 chunk 存在 `overlap` 长度的重合
3. **可复原性（最关键）**：`doc.text[chunk.start_char:chunk.end_char] == chunk.text`
   —— 这条保证溯源定位不会错位
4. **无丢失**：把所有 chunk 去掉重叠拼接后，覆盖了原文的全部非空内容
5. **边界用例**：空文件、单字符文件、纯空行文件不报错，返回空列表
6. **编码**：GBK 文件要么正确读入要么给出清晰报错（不静默乱码）

### 还存在哪些问题

- Markdown 的表格、代码块会被从中间切开（第一版已知缺陷，已记录）
- 未做 Markdown 结构化切分（按标题层级切），第二版考虑
- `overlap` 是字符数而非 token 数，中文场景下够用但不精确

---

## S3 · 向量化（Embedding）

### 实现了什么

`embedder.py` 封装 `sentence-transformers`：

- `encode_documents(texts)` → `(N, 512)` float32，**L2 归一化**
- `encode_query(text)` → `(512,)`，**自动加 bge 前缀**后归一化
- 两处归一化后都做断言：`np.linalg.norm(v) ≈ 1.0`（容差 1e-5）

### 产出物

- `src/rag/embedder.py`, `tests/test_embedder.py`

### 如何验证 ✅

```bash
.venv/Scripts/python.exe -m pytest tests/test_embedder.py -v -s
```

必过断言（`-s` 会打印实际相似度，人工看数值是否合理）：

1. **形状**：`encode_documents(["a","b","c"]).shape == (3, 512)`
2. **归一化**：每一行的 L2 范数 ≈ 1.0
3. **语义有效性（核心）**：
   - 语义相近对（如"怎么安装 CUDA" vs "CUDA 的安装步骤"）余弦 **> 0.75**
   - 语义无关对（如"怎么安装 CUDA" vs "今天中午吃什么"）余弦 **< 0.35**
4. **query 前缀确实加上了**：打印 `encode_query` 实际送入模型的字符串，肉眼确认有前缀；且 `encode_documents` 打印的**没有**前缀
5. **确定性**：同样输入跑两次，向量完全一致（浮点级别相等）

> [!tip] 验收标准 3 的意义
> 这一步是在验证"你装的模型是对的、tokenizer 是对的、池化是对的"。
> 如果相近句相似度只有 0.4，说明模型/用法有问题，后面所有检索质量都无从谈起。
> **这一步不过，绝对不要往下走。**

### 还存在哪些问题

- 首次运行会从 HuggingFace 下载约 350MB 模型，需联网（可配 `HF_ENDPOINT` 镜像）
- 模型加载有 2~5 秒开销，第一版每次启动都重新加载（未做常驻服务）
- 未做批量大小的性能调优

---

## S4 · 向量库：NumPy 版 → FAISS 版

### 实现了什么

- `store_base.py`：定义 `VectorStore` Protocol（`add / search / save / load`）
- `store_numpy.py`：约 30 行，`scores = M @ q` + `argsort`
- `store_faiss.py`：`IndexFlatIP(dim)` + `add` + `search` + `write_index/read_index`
- 两者**实现同一接口**，可无差别替换

### 产出物

- `src/rag/store_base.py`, `src/rag/store_numpy.py`, `src/rag/store_faiss.py`, `tests/test_store.py`

### 如何验证 ✅

```bash
.venv/Scripts/python.exe -m pytest tests/test_store.py -v
```

必过断言：

1. **交叉一致性（本步核心）**：随机生成 100 条 512 维已归一化向量，分别灌入两个实现，
   对同一 query 做 top-5 检索 —— **返回的 id 集合必须完全相同，分数误差 < 1e-5**
2. **存读往返**：`save()` → `load()` 后，检索结果与存盘前完全一致
3. **维度不匹配报错**：传入 768 维向量时给出清晰异常，而不是静默截断
4. **k 边界**：`k > N` 时不崩溃，返回实际可用的数量
5. **空库检索**：不崩，返回空结果

### 还存在哪些问题

- FAISS 只存向量和自增 ID，元数据由外部 `metadata.json` 维护，**顺序必须严格一致**（已写进注释）
- 未做 ANN 索引（`IndexIVFFlat` / `HNSW`），第一版规模不需要
- 未做增量 `add`（第一版每次全量重建）

---

## S5 · 索引落盘：`rag index` 命令

### 实现了什么

`pipeline.index()` 串起 S2→S3→S4，并落盘：

- `data/index/vectors.faiss`（或 `vectors.npy`）
- `data/index/metadata.json`：**人可读**，每个 chunk 的 `chunk_id / text / doc_id / start_char / end_char`

### 产出物

- `src/rag/pipeline.py`
- 运行后生成 `data/index/`

### 如何验证 ✅

```bash
.venv/Scripts/python.exe -m rag index
```

必过检查：

1. 输出统计行：`N 个文档 → M 个 chunk，耗时 X 秒`，且 M > 0
2. `data/index/metadata.json` 存在，用记事本打开**肉眼可读**，第 0 项对应 `chunk_id=0`
3. **确定性**：连跑两次，`M` 相同，`metadata.json` 内容逐字节相同
4. **ID 对齐**：`json.load(...)` 后 `len(data) == 索引中的向量总数`（用 `store.ntotal` 或矩阵行数核对）
5. 空 `data/source` 时给出友好提示，不崩溃

### 还存在哪些问题

- 全量重建，无增量索引；文档多时重复计算全部 embedding
- 未记录文档内容哈希，无法判断"文档是否已变更"
- 未做索引版本管理（模型换了但索引没重建会得到垃圾结果 —— 后续在 metadata 里记模型名）

---

## S6 · 检索 + Echo 问答：`rag ask --echo`

### 实现了什么

- `retriever.py`：query → 向量 → `store.search` → `List[Scored]`（取回文本与来源）
- `rag ask "..."` 的 **Echo 模式**：不调 LLM，直接打印 Top-K 结果

输出格式：

```
[1] score=0.8123  faiss笔记.md  (chars 120-560)
    FAISS 的 IndexFlatIP 中的 IP 指的是 Inner Product（内积）...
[2] score=0.7451  rag笔记.md  (chars 30-480)
    ...
```

### 产出物

- `src/rag/retriever.py`
- `__main__.py` 的 `ask` 子命令（含 `--echo` 与 `--top-k` 参数）

### 如何验证 ✅

```bash
.venv/Scripts/python.exe -m rag ask "FAISS 里 IP 是什么意思" --echo --top-k 3
```

必过检查：

1. 输出 3 条结果，按 score 降序
2. **人眼判定 Top-1 来源正确**（此时还没法自动化，靠你和我的判断）
3. score 全部落在 `[-1, 1]` 区间（若超出说明归一化没做对）
4. `--top-k 10` 而库里只有 5 条时，返回 5 条且不报错
5. 切到 `--store numpy`（通过 config 或参数）跑同一问题，**结果与 FAISS 版一致**

> [!important] 这一步是质量分水岭
> **先别急着接 LLM。** 用 Echo 模式反复试问题，如果 Top-1 经常是错的，
> 接上 LLM 也只会得到"流畅但错误"的答案 —— 而且更难发现。
> 我会在这一步和你一起看若干个实际问题的检索结果。

### 还存在哪些问题

- 纯向量检索对**专有名词、型号、缩写**不敏感（如"IndexFlatIP"可能匹配不上），这是固有弱点
- 无重排、无关键词补充召回
- 长文档里答案分散在多个 chunk 时，Top-3 可能只覆盖一部分

---

## S7 · 生成层：Prompt + Ollama

### 前置动作（需要你操作）

1. 到 `ollama.com` 下载安装 Ollama（Windows 版，一路下一步）
2. `ollama pull qwen2.5:7b-instruct`（约 4.7GB）
3. `ollama serve` 或确认后台服务已起（默认 `127.0.0.1:11434`）

### 实现了什么

- `prompt.py`：构造 Prompt，规则明确
  - 只依据参考资料回答，不许用外部知识
  - 资料中没有就明说"资料中没有提到"
  - 每个关键句末用 `[1]` `[2]` 标注引用编号
  - 引用块按 `[n]（来源文件 · chars a-b）` 格式给出
- `generator.py`：`EchoGenerator` / `OllamaGenerator` / `OpenAIGenerator` 三个实现，同一接口
- `--print-prompt` 开关：打印完整 Prompt 后退出（调试利器）

### 产出物

- `src/rag/prompt.py`, `src/rag/generator.py`
- `config.yaml` 中 `generation.backend` 改为 `ollama`

### 如何验证 ✅

```bash
.venv/Scripts/python.exe -m rag ask "FAISS 里 IP 是什么意思" --print-prompt
.venv/Scripts/python.exe -m rag ask "FAISS 里 IP 是什么意思"
```

必过检查：

1. `--print-prompt` 打印的 Prompt **肉眼可读、结构完整**，参考资料带 `[1][2]` 编号，来源标注清晰
2. 正常模式下返回自然语言答案，**且含有 `[1]` 或 `[2]` 引用标记**
3. 答案结尾附带引用清单（来源文件 + 字符区间 + 相似度分数）
4. **拒答测试**：问一个资料里绝对没有的问题（如"如何用 Python 写区块链"），
   答案应当说"资料中没有提到"而不是编造
5. **故障友好性**：停掉 Ollama 服务后再问，给出清晰报错（"连不上 11434，请确认 ollama serve"）而非堆栈糊脸
6. **可切换**：把 `backend` 改回 `echo`，命令仍可用（证明接口抽象生效）

### 还存在哪些问题

- 7B 模型可能不严格遵循引用格式 → 备用方案：答案与引用清单分开输出，不强求内联标记
- 7B 模型偶尔会"加料"（用自己知识补充）→ 靠 Prompt 约束 + 温度设为 0.2 缓解
- 首字延迟约 1~2 秒（模型加载 + prefill）
- 未做流式输出

---

## S8 · 评测集与指标

### 实现了什么

- `eval/eval_set.jsonl`：15 条标注数据，格式
  `{"q": "...", "gold_source": "xxx.md", "must_terms": ["...", "..."]}`
  构造要求见 `design.md` 5.1（覆盖多文件 / 语义改写 / 关键词型 / 无答案拒答 四类）
- `eval/run_eval.py`：逐条跑检索，计算 **Recall@3** 与 **MRR@3**，输出明细表

### 产出物

- `eval/eval_set.jsonl`, `eval/run_eval.py`, `eval/report.md`（结果快照）

### 如何验证 ✅

```bash
.venv/Scripts/python.exe eval/run_eval.py
```

输出示例：

```
q                                  hit  rank  top1_source        score
FAISS 里 IP 指什么？                ✓    1     faiss笔记.md      0.812
...
Recall@3 = 0.867 (13/15)
MRR@3    = 0.711
```

**验收门槛**：

- Recall@3 ≥ 0.80（15 条中至少 12 条命中）
- 2 条无答案问题上，答案明确拒答
- 逐条明细人工复核一遍，确认没有"命中了但答案是错的"

### 还存在哪些问题

- 15 条样本统计噪声大（1 条差异 = 6.7 个百分点），结论只能定性不能精确量化
- 未评估答案本身的流畅度/正确性（只评估了检索），需人工
- 未做不同参数（chunk_size / top_k）的对照实验 —— 这是第二版最有价值的实验

---

## 完成定义（Definition of Done）

同时满足以下四条才算第一版完成：

1. ✅ `pytest` 全绿
2. ✅ 从空 `data/source` 起，两条命令（`index` → `ask`）端到端出答案
3. ✅ 评测集 Recall@3 ≥ 0.80，2 条拒答问题正确拒答
4. ✅ `README.md` 记录：怎么跑、参数怎么调、**已知局限清单**

完成后产出 `review.md`（代码审查报告）与 `final_report.md`（项目总结 + 第二版路线图）。
