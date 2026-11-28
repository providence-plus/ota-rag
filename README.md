# OTA RAG

汽车 OTA 领域 RAG：法规（UN R156 等）与 UDS 诊断码的检索问答，中文提问也能召回英文资料。

## 如何使用

LLM 用本地 [Ollama](https://ollama.com) 跑，需要你自己装 Ollama、拉模型，并在 `config.yaml` 里把模型名改成你本机的（如 `qwen2.5:1.5b-instruct`）；也可以换 OpenAI 兼容接口，配 `base_url` / `model` / `api_key_env` 即可。

```bash
pip install -r requirements.txt

# 下载 embedding 模型 bge-m3 到 models/bge-m3/（HuggingFace 不可达时走 hf-mirror）

# 拉数据源（白皮书 / UN R156 法规 / Uptane / 开源仓库 / AOSP 文档）
python scripts/ingest_sources.py

# 建索引
python -m rag index

# 命令行问答
python -m rag ask "UDS 协议里 0x34 是干什么的"

# 启动 Web UI
python -m uvicorn web.server:app --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

## Web UI

三个 Tab：知识问答 / 语料管理 / 检索调试。

![知识问答](docs/images/web-qa.png)

![语料管理](docs/images/web-corpus.png)

![检索调试](docs/images/web-retrieve.png)

## 已知问题

- **中英文术语混合检索准确率会下降**：冷门中文行业术语（如「刷写」→ RequestDownload）bge-m3 对齐不准，已用 query 术语扩展缓解，但术语表需人工维护。
- **OTA 等高频词权重过高**：像「OTA 法规」里 OTA 是超高频词，会淹没 regulation 这类判别词，影响检索结果。
