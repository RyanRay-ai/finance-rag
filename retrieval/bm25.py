"""
BM25 关键词检索器（bm25.py）—— 双路召回的关键词路。

技术选型：
    rank_bm25 —— 轻量、纯内存、无需额外服务，适合本地财报语料。

职责：
    1. 从切分好的 chunk（text）构建 BM25 索引（中文按字符 bigram 分词）。
    2. 给定 query，返回 Top-K 匹配 chunk（带 BM25 得分）。

设计说明：
    * 中文没有天然空格分词，这里用「字符 bigram」切分，兼顾子串匹配
      与短语匹配（「营业收入」「股东情况」这类 2-4 字关键词能稳定命中）。
    * rank_bm25 的 BM25Okapi 默认按空格分词，所以本模块在喂进去之前
      先把文本切成 bigram 列表，再用空格 join，复用库的标准实现。
"""

from typing import List, Tuple

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> List[str]:
    """中文 bigram 分词：'营业收入' -> ['营业', '业收', '收入']。

    说明：
      * 单字（长度 1）文本退化为单字，避免空列表。
      * 英文/数字保持原样按空格+字符切，不专门处理（财报里数字以
        千分位逗号出现，bigram 切分不影响 BM25 统计）。
    """
    text = text.strip()
    if not text:
        return []
    if len(text) == 1:
        return [text]
    return [text[i:i + 2] for i in range(len(text) - 1)]


class BM25Retriever:
    """BM25 关键词检索器。

    用法：
        retriever = BM25Retriever()
        retriever.build(chunks)          # chunks: List[dict]，含 text / id / meta
        hits = retriever.search(query, top_k=5)  # -> List[(score, chunk_dict)]
    """

    def __init__(self):
        self._bm25 = None
        self._chunks: List[dict] = []

    @property
    def is_built(self) -> bool:
        return self._bm25 is not None

    def build(self, chunks: List[dict]):
        """用 chunk 文本构建 BM25 索引。chunks 每条需含 'text' 字段。"""
        self._chunks = list(chunks)
        # 关键：把自定义 bigram 分词器作为 tokenizer 传给 BM25Okapi，
        # 让它内部对「原始文本」做分词（而不是预 join 后再被默认 str.split 二次分词）。
        # 否则 BM25 的 idf/tf 全按空格 split，中文 bigram 匹配计数为 0，得分恒 0。
        corpus = [c["text"] for c in self._chunks]
        self._bm25 = BM25Okapi(corpus, tokenizer=tokenize)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, dict]]:
        """返回 Top-K 命中，按 BM25 得分降序，元素为 (score, chunk)。"""
        if self._bm25 is None:
            raise RuntimeError("BM25 索引未构建，请先调用 build()")
        if not tokenize(query):
            return []
        scores = self._bm25.get_scores(tokenize(query))
        # 按得分降序取 top_k
        ranked = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:top_k]
        return [(float(score), self._chunks[idx]) for idx, score in ranked]
