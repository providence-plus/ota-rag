"""数据源摄取脚本（P0）：读 manifest.csv → 下载/复制 → 统一归一化成带
元数据头的 Markdown → 落进 data/source/ → 写摄取报告。

用法：
    .venv/Scripts/python.exe scripts/ingest_sources.py            # 全部源
    .venv/Scripts/python.exe scripts/ingest_sources.py --only OTA003   # 只跑一个源

四种下载方式（download_method）：
    LOCAL  从用户指定的本地路径复制（只复制，绝不动原文件）
    HTTP   curl 下载（走系统代理；对 .google.cn 域名关闭证书校验——
           本机代理会 MITM 证书，2026-11-09 实测确认）
    GIT    浅克隆（--depth 1，可指定 tag/branch）
    HTML   从种子页 BFS 抓取同章节子页（限 /docs/core/ota 前缀）

产出结构（见 plan_ota.md 第 3 节）：
    data/raw/{source_id}/        原始下载物（PDF 原样、git 仓库、html 快照）
    data/source/{source_id}_{slug}/*.md   归一化语料，YAML front matter 带元数据

设计原则延续项目惯例：
    - 每个源独立成功/失败，一个源挂了不拖垮整批（报告里记录原因）
    - 路径一律 pathlib；无魔法数字（常量集中在顶部）
    - PDF 转换走 rag/pdf_parser.py 的守卫逻辑（保留率 < 95% 记 WARNING）
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # 让脚本可以直接 import rag/

from rag.pdf_parser import extract_pdf, word_count  # noqa: E402

MANIFEST = PROJECT_ROOT / "data" / "sources" / "manifest.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SOURCE_DIR = PROJECT_ROOT / "data" / "source"
REPORT_PATH = PROJECT_ROOT / "data" / "sources" / "ingest_report.md"

# AOSP 抓取约束：只抓 OTA 章节域内、BFS 深度 2、最多 12 页（防爬飞）
AOSP_BASE = "https://source.android.google.cn"
AOSP_PREFIX = "/docs/core/ota"
AOSP_MAX_PAGES = 12
AOSP_MAX_DEPTH = 2

# git 仓库里哪些目录算"文档"（源码/测试/CI 配置不进语料）
GIT_DOC_DIRS = {"docs", "documentation", "doc", "manual"}
GIT_DOC_EXTS = {".md", ".rst", ".adoc", ".txt"}
GIT_SKIP_PARTS = {".git", ".github", "tests", "test", "examples", ".ci"}
# 文档目录里的"构建依赖清单"类文件——是给 Sphinx 用的，不是知识（实测 udsoncan 的 doc/requirements.txt 混了进来）
GIT_SKIP_NAMES_PREFIX = ("requirements", "constraint", "Pipfile", "makefile")

# 纯文本产物单文件词数上限（超出会截断报警，防异常大文件拖垮索引）
MAX_WORDS_PER_FILE = 200_000


@dataclass
class SourceResult:
    """单个源的摄取结果，最后汇总进报告。"""
    source_id: str
    title: str
    method: str
    status: str = "OK"          # OK | WARN | FAIL | SKIP
    files: int = 0              # 归一化产出的 md 文件数
    words: int = 0              # 总词数
    notes: list[str] = field(default_factory=list)

    def note(self, msg: str, *, warn: bool = False) -> None:
        self.notes.append(("⚠ " if warn else "· ") + msg)
        if warn and self.status == "OK":
            self.status = "WARN"


# ===========================================================================
# 工具函数
# ===========================================================================
def detect_language(text: str) -> str:
    """粗糙但够用的语言判定：中文占比 > 10% 就算 zh。"""
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return "zh" if cjk > 0.1 * max(cjk + latin, 1) else "en"


def write_md(path: Path, meta: dict, body: str) -> None:
    """写一个带 YAML front matter 的 markdown（元数据头 + 正文）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    front = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip()
    path.write_text(f"---\n{front}\n---\n\n{body}", encoding="utf-8")


def run_cmd(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    """跑外部命令，统一 utf-8 输出（Windows 默认 GBK 会乱码）。"""
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", **kw)


def rst_or_adoc_to_md(text: str, ext: str) -> str:
    """rst / asciidoc 的轻量 Markdown 化（不追求完美，只把标题结构转过来，
    给 P3 的结构化切分当原料；其余标记保留——对检索是可容忍的噪声）。

    - rst 标题：`标题` 下一行是 ===== 或 ----- → 转成 # / ##
    - adoc 标题：`== 标题` → 转成 ## 标题
    """
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if ext == ".rst" and line.strip() and set(nxt.strip()) and set(nxt.strip()) <= {"=", "-"}:
            # rst 下划线式标题：= 是一级，- 是二级
            level = "#" if nxt.strip()[0] == "=" else "##"
            out.append(f"{level} {line.strip()}")
            i += 2
            continue
        if ext == ".adoc":
            m = __import__("re").match(r"^(=+)\s+(.+)$", line.strip())
            if m:
                # adoc: = 一级，== 二级……n 个等号 → n 个 #
                out.append("#" * len(m.group(1)) + " " + m.group(2))
                i += 1
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


# ===========================================================================
# 四路摄取器：LOCAL / HTTP / GIT / HTML
# ===========================================================================
def fetch_local(row: dict, dest: Path, res: SourceResult) -> None:
    src = Path(row["local_path"])
    if not src.exists():
        raise FileNotFoundError(f"本地文件不存在：{src}")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest / src.name)  # 复制而非移动：绝不碰用户原文件
    res.note(f"已从 {src} 复制（原文件保留不动）")


def fetch_http(row: dict, dest: Path, res: SourceResult) -> None:
    url = row["origin_url"]
    dest.mkdir(parents=True, exist_ok=True)
    filename = urllib.parse.urlparse(url).path.rsplit("/", 1)[-1] or "download.pdf"
    # NXP/Aptiv 证书正常；无需 -k。加 UA 防简单反爬
    proc = run_cmd(["curl", "-sfL", "--max-time", "120",
                    "-A", "Mozilla/5.0", "-o", str(dest / filename), url])
    if proc.returncode != 0:
        raise RuntimeError(f"curl 下载失败（exit={proc.returncode}）：{proc.stderr[:200]}")
    res.note(f"HTTP 下载 {filename}")


def fetch_git(row: dict, dest: Path, res: SourceResult) -> None:
    url, version = row["origin_url"], row["version"]
    repo_dir = dest / "repo"
    # 幂等：仓库已存在就不重复克隆（raw 是缓存，重跑时只重新做归一化）
    if repo_dir.exists() and any(repo_dir.iterdir()):
        res.note(f"raw 里已有克隆，跳过下载")
        return
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"]
    if version and version != "latest":
        cmd += ["--branch", version]
    cmd += [url, str(repo_dir)]
    proc = run_cmd(cmd)
    if proc.returncode != 0:
        if version and version != "latest":
            # 指定 tag/branch 失败时降级为默认分支，而不是直接挂掉
            res.note(f"指定 {version} 失败，回退默认分支：{proc.stderr.strip()[:150]}", warn=True)
            proc = run_cmd(["git", "clone", "--depth", "1", url, str(repo_dir)])
        if proc.returncode != 0:
            raise RuntimeError(f"git clone 失败：{proc.stderr[:200]}")
    res.note(f"浅克隆成功（{version}）")


def fetch_html(row: dict, dest: Path, res: SourceResult) -> None:
    """AOSP 文档抓取：BFS 从种子页出发，只走章节内链接。

    本机代理会 MITM 掉 google.cn 的证书 → curl 必须加 -k（2026-11-09 实测）。
    页面是服务端渲染的（正文在 HTML 里），无需浏览器。
    """
    seed = row["origin_url"]
    dest.mkdir(parents=True, exist_ok=True)
    import re as _re

    def fetch(url: str) -> str:
        proc = run_cmd(["curl", "-skL", "--max-time", "60", url])
        if proc.returncode != 0:
            raise RuntimeError(f"抓取失败：{url}")
        return proc.stdout

    seed_path = urllib.parse.urlparse(seed).path
    # BFS 队列：(路径, 深度)
    queue: list[tuple[str, int]] = [(seed_path, 0)]
    seen: set[str] = {seed_path}
    pages: dict[str, str] = {}

    while queue and len(pages) < AOSP_MAX_PAGES:
        path, depth = queue.pop(0)
        url = AOSP_BASE + path + "?hl=zh-cn"
        try:
            html = fetch(url)
        except RuntimeError as e:
            res.note(str(e), warn=True)
            continue
        pages[path] = html
        if depth >= AOSP_MAX_DEPTH:
            continue
        # 站内相对链接发现（同时兼容绝对链接，统一剥域名）
        for href in _re.findall(r'href="([^"]+)"', html):
            p = href.split("?")[0]
            if p.startswith("https://source.android.google.cn"):
                p = p[len(AOSP_BASE):]
            if p.startswith(AOSP_PREFIX) and p not in seen:
                seen.add(p)
                queue.append((p, depth + 1))

    if not pages:
        raise RuntimeError("一页都没抓到，检查网络或页面结构")
    for path, html in pages.items():
        # 路径转文件名：/docs/core/ota/ab → ota_ab.html（防目录过深）
        name = path.replace(AOSP_PREFIX, "").strip("/") or "index"
        (dest / f"{name.replace('/', '_')}.html").write_text(html, encoding="utf-8")
    res.note(f"BFS 抓取 {len(pages)} 页（深度≤{AOSP_MAX_DEPTH}，限 {AOSP_PREFIX} 前缀）")


# ===========================================================================
# 归一化：raw → data/source/*.md
# ===========================================================================
def _base_meta(row: dict) -> dict:
    return {
        "source_id": row["source_id"],
        "title": row["title"],
        "source_type": row["source_type"],
        "origin_url": row["origin_url"],
        "category": row["category"],
        "converted_at": datetime.now().isoformat(timespec="seconds"),
    }


def convert_pdf(row: dict, raw_dir: Path, out_dir: Path, res: SourceResult) -> None:
    pdfs = sorted(raw_dir.rglob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError("raw 目录里没有 PDF")
    for pdf in pdfs:
        r = extract_pdf(pdf)
        if not r.ok:
            res.note(f"{pdf.name} 词数保留率 {r.retention:.1%} < 95%，需人工抽查", warn=True)
        meta = _base_meta(row) | {
            "language": detect_language(r.markdown),
            "converted_from": pdf.name,
            "pages": r.pages,
            "retention": round(r.retention, 3),
        }
        write_md(out_dir / (pdf.stem + ".md"), meta, r.markdown)
        res.files += 1
        res.words += r.words_md
        res.note(f"{pdf.name}：{r.pages} 页，{r.words_md} 词，保留率 {r.retention:.1%}")


def convert_git(row: dict, raw_dir: Path, out_dir: Path, res: SourceResult) -> None:
    repo = raw_dir / "repo"
    if not repo.exists():
        raise FileNotFoundError("git 仓库不存在")
    picked: list[Path] = []
    for f in sorted(repo.rglob("*")):
        if not f.is_file() or f.suffix.lower() not in GIT_DOC_EXTS:
            continue
        rel = f.relative_to(repo)
        # 根 README 收；文档目录收；其余（源码里的字符串、测试夹具）不收
        if rel.parts[0] in GIT_SKIP_PARTS:
            continue
        if rel.name.lower().startswith(GIT_SKIP_NAMES_PREFIX):
            continue  # requirements.txt 等构建清单不是知识
        if rel.name.upper().startswith("README"):
            picked.append(f)
        elif rel.parts[0].lower() in GIT_DOC_DIRS:
            picked.append(f)
    if not picked:
        raise FileNotFoundError("仓库里没找到文档文件（docs/ 等）")

    for f in picked:
        rel = f.relative_to(repo)
        try:
            text = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = f.read_text(encoding="utf-8", errors="replace")
            res.note(f"{rel} 非 UTF-8，按 replace 读入", warn=True)
        if word_count(text) > MAX_WORDS_PER_FILE:
            res.note(f"{rel} 词数超上限，已截断", warn=True)
            text = text[: MAX_WORDS_PER_FILE * 2]
        if f.suffix.lower() in (".rst", ".adoc"):
            text = rst_or_adoc_to_md(text, f.suffix.lower())
        meta = _base_meta(row) | {
            "language": detect_language(text),
            "converted_from": str(rel).replace("\\", "/"),
        }
        # 输出路径压平：docs/source/intro.rst → docs_source_intro.md
        flat = str(rel.with_suffix(".md")).replace("\\", "_").replace("/", "_")
        write_md(out_dir / flat, meta, text)
        res.files += 1
        res.words += word_count(text)
    res.note(f"从仓库挑出 {len(picked)} 个文档文件（目录白名单 + README）")


def convert_html(row: dict, raw_dir: Path, out_dir: Path, res: SourceResult) -> None:
    import html2text
    h = html2text.HTML2Text()
    h.ignore_links = False
    h.ignore_images = True       # 图片 URL 对检索是纯噪声
    h.ignore_tables = False
    h.body_width = 0             # 不自动换行（换行会把表格拆碎）

    htmls = sorted(raw_dir.rglob("*.html"))
    if not htmls:
        raise FileNotFoundError("raw 目录里没有 HTML")
    for f in htmls:
        html = f.read_text(encoding="utf-8")
        # 只取 <main> 或 <devsite-content> 里的正文，避开全站导航/页脚
        import re as _re
        m = _re.search(r"<main[^>]*>(.*?)</main>", html, _re.S)
        body = m.group(1) if m else html
        md = h.handle(body)
        md = _re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
        if word_count(md) < 50:
            res.note(f"{f.name} 正文过短（{word_count(md)} 词），疑似空壳页，已跳过", warn=True)
            continue
        meta = _base_meta(row) | {
            "language": detect_language(md),
            "converted_from": f.name,
        }
        write_md(out_dir / (f.stem + ".md"), meta, md)
        res.files += 1
        res.words += word_count(md)
        res.note(f"{f.name}：{word_count(md)} 词")


FETCHERS = {"LOCAL": fetch_local, "HTTP": fetch_http, "GIT": fetch_git, "HTML": fetch_html}
CONVERTERS = {"PDF": convert_pdf, "GIT": convert_git, "HTML": convert_html}


def slugify(title: str) -> str:
    keep = [c for c in title.lower() if c.isalnum()]
    s = "".join(keep)
    return s[:30] or "src"


def ingest_one(row: dict) -> SourceResult:
    res = SourceResult(row["source_id"], row["title"], row["download_method"])
    raw_dir = RAW_DIR / row["source_id"]
    out_dir = SOURCE_DIR / f"{row['source_id']}_{slugify(row['title'])}"

    t0 = time.perf_counter()
    try:
        # ① 归一化输出目录幂等：重跑前先清掉旧产物，防止残留陈旧文件
        if out_dir.exists():
            shutil.rmtree(out_dir)
        # ② 下载/复制
        FETCHERS[row["download_method"]](row, raw_dir, res)
        # ③ 归一化
        CONVERTERS[row["source_type"]](row, raw_dir, out_dir, res)
    except Exception as e:  # noqa: BLE001 单源失败不拖垮整批，原因进报告
        res.status = "FAIL"
        res.note(f"失败：{e}")
    res.note(f"耗时 {time.perf_counter() - t0:.1f}s")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="按 manifest 摄取数据源")
    ap.add_argument("--only", help="只跑指定 source_id（调试用）")
    args = ap.parse_args()

    # utf-8-sig：自动剥掉可能存在的 BOM（Windows 编辑器常偷偷加），
    # 否则 BOM 会粘在第一个字段名上，source_id 全部读不出来
    with MANIFEST.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("source_id")]
    if args.only:
        rows = [r for r in rows if r["source_id"] == args.only]
    print(f"共 {len(rows)} 个数据源，开始摄取…\n")

    results = [ingest_one(r) for r in rows]

    # 汇总报告
    lines = [
        "# Ingest Report",
        f"\n生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"\n| 源 | 方式 | 状态 | 文件数 | 词数 | 备注 |",
        f"|---|---|---|---|---|---|",
    ]
    for r in results:
        notes = "<br>".join(r.notes)
        lines.append(f"| {r.source_id} {r.title} | {r.method} | {r.status} | {r.files} | {r.words} | {notes} |")
    ok = sum(1 for r in results if r.status in ("OK", "WARN"))
    warn = sum(1 for r in results if r.status == "WARN")
    fail = sum(1 for r in results if r.status == "FAIL")
    lines.append(f"\n**汇总**：{ok} 成功（含 {warn} 个警告）/ {fail} 失败，"
                 f"总词数 {sum(r.words for r in results):,}")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n报告已写入 {REPORT_PATH}")


if __name__ == "__main__":
    main()
