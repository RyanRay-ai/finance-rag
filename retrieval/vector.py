"""
向量检索器（vector.py）—— 双路召回的语义路。

职责：
    1. 封装 Chroma 查询（复用阶段 1 的 collection）。
    2. 给定 query，用 DashScope embedding 把 query 向量化，做相似度检索，
       返回 Top-K 命中（带余弦相似度得分）。

说明：
    * Chroma 返回的 distance 是「距离」，空间为 cosine 时
      距离 = 1 - 余弦相似度。这里换算回相似度（越大越相关），
      与 BM25 得分、RRF 融合统一"越大越好"的约定。
"""

from typing import List, Tuple

from config import settings
from data_layer.vectorstore import DashScopeEmbedder


class VectorRetriever:
    """向量（语义）检索器。

    用法：
        retriever = VectorRetriever(collection)
        hits = retriever.search(query, top_k=5)  # -> List[(score, dict)]
        # score 为余弦相似度 [0, 1]，越大越相关
    """

    def __init__(self, collection, embedder=None):
        self._collection = collection
        self._embedder = embedder or DashScopeEmbedder()

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, dict]]:
        """向量检索 Top-K，返回 (相似度, chunk)。"""
        vec = self._embedder.embed([query])[0]
        res = self._collection.query(
            query_embeddings=[vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        hits: List[Tuple[float, dict]] = []
        # res 各字段都是 List[List[...]]，取第一层（单条 query）
        docs = (res["documents"] or [[]])[0]
        metas = (res["metadatas"] or [[]])[0]
        dists = (res["distances"] or [[]])[0]
        ids = (res.get("ids") or [[]])[0]
        for i, doc in enumerate(docs):
            sim = 1.0 - float(dists[i]) if i < len(dists) else 0.0
            hits.append((sim, {
                "id": ids[i] if i < len(ids) else "",
                "text": doc,
                "meta": metas[i] if i < len(metas) else {},
            }))
        return hits
