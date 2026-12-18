import asyncio
import hashlib
import math
import os
import re
import threading
from functools import lru_cache


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()
        self.dim = None

    def _load(self):
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding
                self._model = TextEmbedding(self.model_name, cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"))
                self.dim = len(next(iter(self._model.embed(["probe"]))))
        return self._model

    def embed_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        with self._lock:
            return [v.tolist() for v in model.embed(texts)]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_sync, texts)

    async def embed_one(self, text: str) -> list[float]:
        return (await self.embed([text]))[0]

    def warmup(self):
        self._load()
        return self.dim


class HashEmbedder:
    def __init__(self, dim: int = 256):
        self.model_name = f"hash-{dim}"
        self.dim = dim

    def embed_sync(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in re.findall(r"\w+", text.lower()):
                for gram in {tok[i:i + 4] for i in range(max(1, len(tok) - 3))}:
                    h = int(hashlib.md5(gram.encode()).hexdigest(), 16)
                    vec[h % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out

    async def embed(self, texts):
        return self.embed_sync(texts)

    async def embed_one(self, text):
        return self.embed_sync([text])[0]

    def warmup(self):
        return self.dim


@lru_cache(maxsize=4)
def get_embedder(model_name: str):
    if model_name.startswith("hash"):
        return HashEmbedder()
    return Embedder(model_name)
