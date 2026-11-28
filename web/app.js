/* ===========================================================================
   OTA Engineering Knowledge Base —— 前端交互
   纯原生 JS，通过 fetch 调同源 FastAPI 后端（web/server.py）。
   三个 Tab 对应 RAG 三条流水线：
     知识问答 -> POST /api/ask         （在线问答）
     语料管理 -> GET /api/corpus 等     （离线索引的视图与重建）
     检索调试 -> POST /api/retrieve     （检索质量验证）
   =========================================================================== */

"use strict";

// ---------- 基础工具 ----------

/** HTML 转义：语料文本可能含 < > & 等字符，必须转义防注入/防渲染错乱。 */
function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

async function fetchJSON(url, options) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    let detail = "";
    try {
      const body = await resp.json();
      detail = body.detail || JSON.stringify(body);
    } catch (_) {
      detail = await resp.text();
    }
    throw new Error(detail || `HTTP ${resp.status}`);
  }
  return resp.json();
}

function $(id) {
  return document.getElementById(id);
}

/** 数字格式化：千分位，方便读 2079 -> 2,079 */
function fmt(n) {
  return (n ?? 0).toLocaleString("zh-CN");
}

// ---------- 全局状态 ----------

let corpusCache = null; // 语料清单（含 sources / documents / summary）

// ---------- Tab 切换 ----------

function initTabs() {
  const tabs = document.querySelectorAll(".tab");
  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      tabs.forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");

      document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
      $("panel-" + tab.dataset.tab).classList.add("active");
    });
  });
}

// ---------- 健康检查（页脚状态） ----------

async function checkHealth() {
  const footer = $("footer");
  try {
    const h = await fetchJSON("/api/health");
    footer.innerHTML =
      `<span>本地 RAG 后端 · ${esc(h.model)} · ${fmt(h.chunk_count)} chunks · ` +
      `chunk_size=${h.chunk_size} · alpha=${h.alpha} · 生成后端 ${esc(h.backend)}</span>`;
  } catch (e) {
    footer.innerHTML = `<span style="color:#b91c1c">后端未连接：${esc(e.message)}</span>`;
  }
}

// ---------- 加载语料（填充两个下拉 + 渲染语料管理页） ----------

async function loadCorpus() {
  corpusCache = await fetchJSON("/api/corpus");

  // 知识域下拉（知识问答页）
  const qaSource = $("qa-source");
  const uploadSource = $("upload-source");
  qaSource.innerHTML = '<option value="">全部知识域</option>';
  uploadSource.innerHTML = '<option value="">归属：新建「_uploads」</option>';

  for (const s of corpusCache.sources || []) {
    const label = s.title && s.title !== s.source_id
      ? `${s.source_id} · ${s.title}`
      : s.source_id;
    qaSource.insertAdjacentHTML("beforeend",
      `<option value="${esc(s.source_id)}">${esc(label)}</option>`);
    uploadSource.insertAdjacentHTML("beforeend",
      `<option value="${esc(s.source_id)}">${esc(label)}</option>`);
  }

  renderCorpus();
}

function renderCorpus() {
  if (!corpusCache) return;

  // 顶部统计
  const sum = corpusCache.summary;
  $("stat-doc").textContent = fmt(sum.doc_count);
  $("stat-chunk").textContent = fmt(sum.chunk_count);
  $("stat-source").textContent = fmt(sum.source_count);
  $("stat-pending").textContent = fmt(sum.pending_count);

  // 按 source_id 分组渲染文档列表
  const list = $("corpus-list");
  list.innerHTML = "";

  const groups = new Map();
  for (const d of corpusCache.documents) {
    const key = d.source_id || "(未标记)";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(d);
  }

  for (const [sourceId, docs] of groups) {
    const group = document.createElement("div");
    group.className = "corpus-source-group";

    const chunkSum = docs.reduce((a, b) => a + (b.chunk_count || 0), 0);
    const head = document.createElement("div");
    head.className = "corpus-source-head";
    head.innerHTML =
      `<span class="corpus-source-id">${esc(sourceId)}</span>` +
      `<span class="corpus-source-title">${esc(docs[0]?.title || "")}</span>` +
      `<span class="corpus-source-count">${docs.length} 篇 · ${fmt(chunkSum)} chunks</span>`;
    group.appendChild(head);

    for (const d of docs) {
      const row = document.createElement("div");
      row.className = "doc-row";
      const statusCls = d.indexed ? "indexed" : "pending";
      const statusText = d.indexed ? "已索引" : "待索引";
      row.innerHTML =
        `<span class="doc-name" title="${esc(d.doc_id)}">${esc(d.title || d.doc_id)}</span>` +
        `<span class="doc-chunks">${fmt(d.chunk_count)} chunks</span>` +
        `<span class="doc-status ${statusCls}">${statusText}</span>`;
      group.appendChild(row);
    }

    list.appendChild(group);
  }
}

// ---------- Tab 1：知识问答 ----------

function initQA() {
  const input = $("qa-input");
  const submit = $("qa-submit");

  // 常见查询：点击填入输入框
  document.querySelectorAll(".common-list li").forEach((li) => {
    li.addEventListener("click", () => {
      input.value = li.dataset.q;
      input.focus();
    });
  });

  async function doAsk() {
    const question = input.value.trim();
    if (!question) return;

    const resultBox = $("qa-result");
    resultBox.classList.remove("hidden");
    resultBox.innerHTML = '<p class="hint">检索中…</p>';
    submit.disabled = true;

    try {
      const data = await fetchJSON("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          source: $("qa-source").value || null,
        }),
      });
      renderAnswer(data);
    } catch (e) {
      resultBox.innerHTML = `<p class="hint" style="color:#b91c1c">查询失败：${esc(e.message)}</p>`;
    } finally {
      submit.disabled = false;
    }
  }

  submit.addEventListener("click", doAsk);
  input.addEventListener("keydown", (e) => {
    // Ctrl/Cmd + Enter 提交，避免误触
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") doAsk();
  });
}

function renderAnswer(data) {
  const resultBox = $("qa-result");
  const mode = data.mode === "llm" ? "LLM 生成" : "检索模式（echo，未生成答案）";
  const note = data.error ? ` · LLM 调用失败：${data.error}` : "";

  let html = "";

  if (data.mode === "llm" && data.answer) {
    html +=
      '<div class="answer-card">' +
      '<span class="answer-label">回答</span>' +
      `<p class="answer-text">${esc(data.answer)}</p>` +
      `<p class="mode-note">${esc(mode)}${esc(note)}</p>` +
      "</div>";
  } else {
    html +=
      '<div class="answer-card">' +
      '<span class="answer-label">回答</span>' +
      `<p class="answer-text" style="color:#9ca3af">（未生成答案，仅展示检索到的参考资料）</p>` +
      `<p class="mode-note">${esc(mode)}${esc(note)}</p>` +
      "</div>";
  }

  if (data.citations && data.citations.length) {
    html += '<h3 class="block-title">引用来源</h3>';
    for (const c of data.citations) {
      html +=
        '<div class="citation">' +
        '<div class="citation-head">' +
        `<span class="citation-rank">${c.rank}</span>` +
        `<span class="citation-doc">${esc(c.title || c.doc_id)}</span>` +
        `<span class="citation-score">score ${c.score.toFixed(4)}</span>` +
        "</div>" +
        `<p class="citation-text">${esc(c.text)}</p>` +
        `<p class="citation-meta">${esc(c.source_id || "—")} · ${esc(c.doc_id)} · ` +
        `字符 ${c.start_char}-${c.end_char}</p>` +
        "</div>";
    }
  } else {
    html += '<p class="hint">没有检索到相关资料。</p>';
  }

  resultBox.innerHTML = html;
}

// ---------- Tab 2：语料管理 ----------

function initCorpus() {
  // 上传
  $("upload-submit").addEventListener("click", async () => {
    const fileInput = $("upload-file");
    const msg = $("upload-msg");
    if (!fileInput.files.length) {
      msg.textContent = "请先选择文件";
      return;
    }
    const file = fileInput.files[0];
    const form = new FormData();
    form.append("file", file);
    form.append("source_id", $("upload-source").value);

    msg.textContent = "上传中…";
    try {
      const r = await fetchJSON("/api/upload", { method: "POST", body: form });
      msg.textContent = `${file.name} → ${r.message}`;
      fileInput.value = "";
    } catch (e) {
      msg.textContent = `上传失败：${e.message}`;
      return;
    }
    // 刷新列表与上传结果分离：列表刷新失败不应误报为「上传失败」
    try {
      await loadCorpus(); // 新文档会显示为「待索引」
    } catch (e) {
      msg.textContent += "（列表刷新失败，可手动刷新页面）";
    }
  });

  // 重新索引（轮询进度）
  $("reindex-submit").addEventListener("click", async () => {
    const btn = $("reindex-submit");
    btn.disabled = true;
    try {
      await fetchJSON("/api/reindex", { method: "POST" });
      pollReindex();
    } catch (e) {
      $("reindex-text").textContent = `启动失败：${e.message}`;
      btn.disabled = false;
    }
  });
}

let reindexHideTimer = null; // 重建完成后延迟隐藏进度条的定时器（避免误藏第二次重建）

function pollReindex() {
  const box = $("reindex-progress");
  const fill = $("reindex-fill");
  const text = $("reindex-text");
  // 若上一次的隐藏定时器还没触发就再次重建，先取消它，避免进度条被旧定时器误隐藏
  if (reindexHideTimer) {
    clearTimeout(reindexHideTimer);
    reindexHideTimer = null;
  }
  box.classList.remove("hidden");

  const timer = setInterval(async () => {
    let s;
    try {
      s = await fetchJSON("/api/reindex/status");
    } catch (e) {
      clearInterval(timer);
      text.textContent = `查询进度失败：${e.message}`;
      $("reindex-submit").disabled = false;
      return;
    }

    const pct = Math.round((s.progress || 0) * 100);
    fill.style.width = pct + "%";
    text.textContent = `${s.stage || ""} ${pct}%${s.message ? " · " + s.message : ""}`;

    if (s.status === "done") {
      clearInterval(timer);
      text.textContent = `完成 · ${s.message}`;
      $("reindex-submit").disabled = false;
      reindexHideTimer = setTimeout(() => {
        box.classList.add("hidden");
        reindexHideTimer = null;
      }, 4000);
      await checkHealth();
      await loadCorpus(); // 索引变了，刷新语料
    } else if (s.status === "error") {
      clearInterval(timer);
      text.textContent = `失败 · ${s.message}`;
      $("reindex-submit").disabled = false;
    }
  }, 2000);
}

// ---------- Tab 3：检索调试 ----------

function initDebug() {
  $("debug-submit").addEventListener("click", async () => {
    const query = $("debug-input").value.trim();
    if (!query) return;

    const btn = $("debug-submit");
    const resultBox = $("debug-result");
    btn.disabled = true;
    resultBox.innerHTML = '<p class="hint">三路检索中…</p>';

    try {
      const data = await fetchJSON("/api/retrieve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          top_k: parseInt($("debug-topk").value, 10),
        }),
      });
      renderDebug(data);
    } catch (e) {
      resultBox.innerHTML = `<p class="hint" style="color:#b91c1c">对比失败：${esc(e.message)}</p>`;
    } finally {
      btn.disabled = false;
    }
  });
}

function renderDebug(data) {
  // 交叉验证状态
  const cons = $("debug-consistent");
  cons.classList.remove("hidden");
  if (data.consistent) {
    cons.className = "consistent ok";
    cons.textContent = "✓ 交叉验证通过：FAISS 与 NumPy 两条独立实现的结果完全一致（误差 < 1e-5）";
  } else {
    cons.className = "consistent bad";
    cons.textContent = "✗ 交叉验证失败：FAISS 与 NumPy 结果不一致，请检查索引";
  }

  const col = (title, tag, rows, full) => {
    if (!rows || !rows.length) {
      return `<div class="debug-col${full ? " full" : ""}">` +
        `<h4 class="debug-col-title">${title} <span class="tag">${tag}</span></h4>` +
        '<p class="hint">无结果</p></div>';
    }
    let items = "";
    for (const r of rows) {
      items +=
        '<div class="debug-item">' +
        '<div class="debug-item-head">' +
        `<span class="debug-item-rank">${r.rank}</span>` +
        `<span class="debug-item-doc" title="${esc(r.doc_id)}">${esc(r.source_id)} · ${esc(r.title)}</span>` +
        `<span class="debug-item-score">${r.score.toFixed(4)}</span>` +
        "</div>" +
        `<p class="debug-item-snippet">${esc(r.snippet)}</p>` +
        "</div>";
    }
    return `<div class="debug-col${full ? " full" : ""}">` +
      `<h4 class="debug-col-title">${title} <span class="tag">${tag}</span></h4>${items}</div>`;
  };

  $("debug-result").innerHTML =
    col("向量检索 · FAISS", "IndexFlatIP", data.vector_faiss, false) +
    col("向量检索 · NumPy", "暴力点积", data.vector_numpy, false) +
    col("关键词检索 · BM25", "精确匹配", data.bm25, false) +
    col(`融合排序 · alpha=${data.alpha}`, "fuse", data.fused, false);
}

// ---------- 启动 ----------

async function main() {
  initTabs();
  initQA();
  initCorpus();
  initDebug();
  await checkHealth();
  try {
    await loadCorpus();
  } catch (e) {
    console.warn("加载语料失败：", e);
  }
}

main();
