"""知识库检索：把 6 篇文档切成小节，返回最相关的几段。

【两种召回方式，用途不同】
- `search_vector`：向量检索（bge-m3 嵌入 + 余弦相似度）。**这是主用方式**，
  语义相近但用词不同的情况它能召回（问"退钱要多久"能命中"退款到账时效"）。
- `search_keyword`：字符二元组匹配。留作对照，用来看"换个召回方式，失效点会不会变"。
  它的毛病是不会表达"没有"——总能凑出 top-k，噪声以"看起来相关"的形式进入上下文。

【切分粒度】
按 Markdown 的 `##` 小节切。一节一个语义单元（比如"七天无理由"、"大额订单·人工复核"），
比整篇细，比句子粗——太细会丢上下文，太粗会把不相关的内容一起塞进去。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from rag.embedder import Embedder, cosine

KB_DIR = Path("rag/kb")


@dataclass(frozen=True)
class Chunk:
    doc: str        # 来自哪篇（文件名，不含扩展名）
    heading: str    # 小节标题
    text: str       # 小节正文（含标题）

    @property
    def ref(self) -> str:
        return "{0}·{1}".format(self.doc, self.heading)


def _bigrams(text: str) -> set[str]:
    """字符二元组。去掉标点和空白，中文按字切。"""
    cleaned = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9%]", "", text)
    return {cleaned[i:i + 2] for i in range(len(cleaned) - 1)}


def load_chunks(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """按 `##` 小节切文档。标题之前的内容单独算一节。"""
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        parts = re.split(r"^##\s+", text, flags=re.M)
        head = parts[0].strip()
        if head:
            chunks.append(Chunk(path.stem, "总述", head))
        for part in parts[1:]:
            lines = part.splitlines()
            heading = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
            if body:
                chunks.append(Chunk(path.stem, heading, "## {0}\n{1}".format(heading, body)))
    return chunks


def search_vector(query: str, top_k: int = 3, kb_dir: Path = KB_DIR,
                  embedder: Embedder | None = None) -> list[tuple[Chunk, float]]:
    """向量检索。分数为余弦相似度，范围 -1~1，越大越相关。

    阈值 0.3：低于它的不返回。**这一点很关键**——它让检索器能表达"我没有"，
    而关键词版做不到（总能凑出 top-3）。有了这个阈值，"检索为空"这个象限才测得到。
    """
    emb = embedder or Embedder()
    chunks = load_chunks(kb_dir)
    vectors = emb.embed([c.text for c in chunks])
    qv = emb.embed([query])[0]
    scored = [(chunk, cosine(qv, vec)) for chunk, vec in zip(chunks, vectors)]
    scored = [(c, s) for c, s in scored if s >= 0.3]
    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


def search_keyword(query: str, top_k: int = 3, kb_dir: Path = KB_DIR) -> list[tuple[Chunk, float]]:
    """字符二元组匹配。留作对照，默认不用。分数为 0 的不返回。"""
    q = _bigrams(query)
    if not q:
        return []
    scored = []
    for chunk in load_chunks(kb_dir):
        c = _bigrams(chunk.text)
        overlap = len(q & c)
        if not overlap:
            continue
        scored.append((chunk, overlap / math.sqrt(len(c) or 1)))
    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


RETRIEVERS = {"vector": search_vector, "keyword": search_keyword}


# 工具声明，格式与 evalkit 里其它工具一致（loop 直接吃）
SEARCH_TOOL_SCHEMA: dict = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "在《售后规则手册》里检索相关段落。问规则、条件、金额比例、时效时先用它查，"
                       "不要凭记忆回答。返回最相关的 3 段，附出处。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索关键词，用业务词，例如「非VIP 退款 手续费」"},
            },
            "required": ["query"],
        },
    },
}
