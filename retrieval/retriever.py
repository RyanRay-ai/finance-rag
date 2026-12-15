"""
统一检索入口（retriever.py）—— 双路召回 + RRF 融合的对外门面。

供 rerank（阶段 3）和编排层（阶段 4）调用，屏蔽内部三块细节：
    BM25（关键词） + 向量（语义） → RRF 融合 → 返回统一结构的 Top-N。

对外契约：
    HybridRetriever.search(query, top_n=None) -> List[dict]
        每条 dict = {"id", "text", "meta", "score"}，score 为 RRF 得分（越大越相关）。
    HybridRetriever.search_vector_only(query, top_k)  /  search_bm25_only(query, top_k)
        供消融实验对比单路效果。

索引构建：
    BM25 是纯内存索引，需要「全量 chunk 文本」来构建。数据来源有两种：
      1. 从 Chroma 读出全部 doc（默认，与向量库严格对齐）。
      2. 从 data/chunks_dump/*.jsonl 读（无需启动 Chroma，更快）。
    默认走 Chroma（保证 BM25 与向量库语料一致），可传 chunks 覆盖。
"""

from typing import List, Optional

from config import settings
from data_layer.vectorstore import build_chroma_client, get_or_create_collection
from .bm25 import BM25Retriever
from .vector import VectorRetriever
from .fusion import rrf_fusion


class HybridRetriever:
    """BM25 + 向量 双路召回 + RRF 融合。"""

    def __init__(self, collection=None, chunks: Optional[List[dict]] = None):
        """
        参数：
            collection  Chroma collection（None 时按 settings 自动创建/打开）。
            chunks      可选，直接指定用于构建 BM25 索引的 chunk 列表
                        （每条含 text / id / meta）。不传则从 Chroma 读出。
        """
        self._collection = collection or get_or_create_collection(
            build_chroma_client()
        )
        self._vector = VectorRetriever(self._collection)
        self._bm25 = BM25Retriever()

        if chunks is None:
            chunks = self._load_chunks_from_chroma()
        self._chunks = chunks
        self._bm25.build(chunks)

    # ------------------------------------------------------------------
    # 内部：从 Chroma 读出全部 chunk（构建 BM25 用）
    # ------------------------------------------------------------------
    def _load_chunks_from_chroma(self) -> List[dict]:
        res = self._collection.get(
            include=["documents", "metadatas"],
        )
        docs = res["documents"] or []
        metas = res["metadatas"] or []
        ids = res["ids"] or []
        return [
            {"id": ids[i], "text": docs[i], "meta": metas[i]}
            for i in range(len(docs))
        ]

    def rebuild_bm25(self):
        """从当前 Chroma collection 全量重建 BM25 索引。

        入库后 Chroma 已写入新 chunk，但进程内 BM25 是内存索引、不会自动跟新，
        需显式重建才能让新增文档被关键词路搜到（否则需重启进程）。
        复用 __init__ 里 chunks is None 时的 _load_chunks_from_chroma() 逻辑，
        不另写一套。
        """
        chunks = self._load_chunks_from_chroma()
        self._chunks = chunks
        self._bm25.build(chunks)

    # ------------------------------------------------------------------
    # 对外：双路召回 + RRF
    # ------------------------------------------------------------------
    def search(self, query: str, top_n: Optional[int] = None) -> List[dict]:
        """双路召回 + RRF 融合，返回统一结构 Top-N。"""
        top_n = top_n or settings.RRF_TOP_N
        rank_lists = []
        if settings.ENABLE_VECTOR:
            rank_lists.append(self._vector.search(query, top_k=settings.VECTOR_TOP_K))
        if settings.ENABLE_BM25:
            rank_lists.append(self._bm25.search(query, top_k=settings.BM25_TOP_K))
        fused = rrf_fusion(rank_lists, k=settings.RRF_K, top_n=top_n)
        return [
            {"id": c["id"], "text": c["text"], "meta": c["meta"], "score": s}
            for s, c in fused
        ]

    # ------------------------------------------------------------------
    # 对外：单路（消融实验用）
    # ------------------------------------------------------------------
    def search_vector_only(self, query: str, top_k: Optional[int] = None) -> List[dict]:
        top_k = top_k or settings.VECTOR_TOP_K
        hits = self._vector.search(query, top_k=top_k)
        return [
            {"id": c["id"], "text": c["text"], "meta": c["meta"], "score": s}
            for s, c in hits
        ]

    def search_bm25_only(self, query: str, top_k: Optional[int] = None) -> List[dict]:
        top_k = top_k or settings.BM25_TOP_K
        hits = self._bm25.search(query, top_k=top_k)
        return [
            {"id": c["id"], "text": c["text"], "meta": c["meta"], "score": s}
            for s, c in hits
        ]
