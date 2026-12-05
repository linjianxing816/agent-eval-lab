"""文本嵌入：调 SiliconFlow 的 BAAI/bge-m3，带本地缓存。

【为什么单独一个文件】
嵌入要花钱、要联网、有延迟。评测要能反复重跑，所以向量必须缓存到磁盘：
第一次算完，后面重判、换 top-k、做对照实验都不再调接口。

【缓存键用文本哈希，不用序号】
小节切分方式一变，序号全乱；按文本内容哈希，改一个字才重算那一条。

【为什么用 bge-m3】
中文检索效果好，1024 维，SiliconFlow 上直接可用（与 MODEL_B 同一把 key）。
不引入 sentence-transformers / torch：本地装模型要几百 MB，还要处理下载和 GPU 适配，
而这个项目只有 28 个小节，纯 Python 算余弦足够快（微秒级）。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

CACHE = Path("rag/.cache/embeddings.json")
MODEL = "BAAI/bge-m3"


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class Embedder:
    def __init__(self, model: str = MODEL, cache_path: Path = CACHE) -> None:
        load_dotenv()
        self.model = model
        self.base = (os.getenv("MODEL_B_BASE_URL") or "").rstrip("/")
        self.key = os.getenv("MODEL_B_API_KEY") or ""
        self.cache_path = cache_path
        self.cache: dict[str, list[float]] = {}
        if cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.calls = 0

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """返回与入参等长的向量列表。命中缓存的直接取，缺的批量请求。"""
        missing = [t for t in texts if _key(t) not in self.cache]
        if missing:
            if not self.base or not self.key:
                raise RuntimeError("缺少 MODEL_B_BASE_URL / MODEL_B_API_KEY，无法计算嵌入")
            for start in range(0, len(missing), 32):
                batch = missing[start:start + 32]
                resp = httpx.post(
                    self.base + "/embeddings",
                    headers={"Authorization": "Bearer " + self.key,
                             "Content-Type": "application/json"},
                    json={"model": self.model, "input": batch},
                    timeout=60.0,
                )
                resp.raise_for_status()
                for text, item in zip(batch, resp.json()["data"]):
                    self.cache[_key(text)] = item["embedding"]
                self.calls += 1
            self._save()
        return [self.cache[_key(t)] for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
