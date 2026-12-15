"""
编排主流程（pipeline.py）—— 阶段 4：把整条问答链路串起来。

完整链路：
    query 改写 → 双路召回(BM25+向量) → RRF 融合 → bge-reranker 重排 → LLM 生成（带引用）

对外契约：
    pipeline = RagPipeline()
    result = pipeline.answer(query)  # -> dict
        {
            "answer": str,          # 最终答案（含 [n] 引用标注）
            "rewritten_query": str, # 改写后的问题（未启用/未改写时 == 原问题）
            "sources": [            # 引用来源（重排后的 Top-N）
                {"index": 1, "text": str, "meta": dict, "score": float},
                ...
            ],
        }

设计原则：
    编排逻辑只负责「按顺序调用各层」，不写死任何参数——是否改写、生成参数、
    是否重排等全部读 config/settings.py。各层（检索/重排）的细节不在这里重复实现。
"""

from typing import List, Optional

from config import settings
from config.prompts import QA_SYSTEM_PROMPT_V2, QA_USER_PROMPT_V2, EMPTY_CONTEXT_PLACEHOLDER
from retrieval.retriever import HybridRetriever
from rerank.reranker import Reranker
from .rewriter import QueryRewriter
from .llm import get_chat


def _format_context(sources: List[dict]):
    """把来源列表拼成带 [编号] 前缀的参考资料文本，喂给 LLM。

    带字符上限裁剪（settings.MAX_CONTEXT_CHARS）：
        从头累加，一旦累计字符数超过上限就停止，丢掉更靠后的来源
        （重排已按相关性排序，砍尾部最安全）。
        若单条来源本身巨长（单条就超上限），保留这一条但截断到上限，
        避免整条丢弃导致 context 为空。

    返回 (context, included_sources)：
        context           拼好的字符串（空来源时为占位符）。
        included_sources  实际入选 prompt 的来源子列表（按原顺序），
                          编号 1-based 连续，与 context 里的 [n] 一一对应。
    """
    if not sources:
        return EMPTY_CONTEXT_PLACEHOLDER, []

    limit = settings.MAX_CONTEXT_CHARS
    parts = []
    included = []
    total = 0
    for i, s in enumerate(sources, start=1):
        piece = f"[{i}] {s['text']}"
        # 累计时把换行符也算进去，确保最终 len(context) 严格 <= limit
        add_len = len(piece) + (1 if parts else 0)
        if total + add_len > limit:
            # 超限：若当前是第一条来源且还没内容，保留这一条并截断到 limit
            remain = limit - total - (1 if parts else 0)
            if remain <= 0:
                break
            piece = piece[:remain]
            parts.append(piece)
            included.append(s)
            total += len(piece) + (1 if len(parts) > 1 else 0)
            break
        parts.append(piece)
        included.append(s)
        total += add_len
    return "\n".join(parts), included


class RagPipeline:
    """完整问答编排门面。检索/重排模型懒加载，进程内复用。"""

    def __init__(self, retriever: Optional[HybridRetriever] = None,
                 reranker: Optional[Reranker] = None,
                 rewriter: Optional[QueryRewriter] = None):
        # 三个组件都懒加载：首次 answer() 时才真正初始化（模型加载较重）。
        self._retriever = retriever
        self._reranker = reranker
        self._rewriter = rewriter
        self._chat = None

    # ------------------------------------------------------------------
    # 懒加载
    # ------------------------------------------------------------------
    def _ensure_retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever()
        return self._retriever

    def _ensure_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def _ensure_rewriter(self) -> QueryRewriter:
        if self._rewriter is None:
            self._rewriter = QueryRewriter()
        return self._rewriter

    def _ensure_chat(self):
        if self._chat is None:
            self._chat = get_chat()
        return self._chat

    # ------------------------------------------------------------------
    # 检索子流程（供 answer 与外部对比改写前后效果复用）
    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_n: Optional[int] = None) -> List[dict]:
        """改写后 query 的「召回 → RRF → 重排」全流程，返回重排后的来源列表。"""
        candidates = self._ensure_retriever().search(query, top_n=top_n)
        if not candidates:
            return []
        if settings.ENABLE_RERANK:
            return self._ensure_reranker().rerank(query, candidates)
        return candidates

    # ------------------------------------------------------------------
    # 对外主入口
    # ------------------------------------------------------------------
    def _prepare(self, query: str):
        """「改写 → 召回 → RRF → 重排 → 拼 context」公共子流程。

        answer() 与 answer_stream() 共用，避免重复。
        返回 (rewritten, included_sources, system, user)，其中 included_sources
        是 _format_context 实际入选 prompt 的来源（裁剪后编号连续）。
        """
        # 1. query 改写
        rewritten = self._ensure_rewriter().rewrite(query)

        # 2. 用「改写后的 query」走检索（召回 + RRF + 重排）
        sources = self.retrieve(rewritten)

        # 3. 拼 context + 组装 system/user
        context, included = _format_context(sources)
        system = QA_SYSTEM_PROMPT_V2.format(context=context)
        user = QA_USER_PROMPT_V2.format(input=query)

        return rewritten, included, system, user

    def answer(self, query: str) -> dict:
        """完整问答：改写 → 召回 → RRF → 重排 → 生成。"""
        rewritten, sources, system, user = self._prepare(query)

        # 4. LLM 生成（带引用）
        answer_text = self._ensure_chat().chat(
            system=system,
            user=user,
            temperature=settings.GENERATE_TEMPERATURE,
            timeout=settings.GENERATE_TIMEOUT,
        )

        # 5. 组装返回：只返回实际入选 prompt 的来源，编号 1-based 连续，与答案 [n] 对应
        sources_out = [
            {"index": i, "text": s["text"], "meta": s["meta"], "score": s["score"]}
            for i, s in enumerate(sources, start=1)
        ]

        return {
            "answer": answer_text,
            "rewritten_query": rewritten,
            "sources": sources_out,
        }

    def answer_stream(self, query: str):
        """真流式问答生成器：复用 answer() 的「改写→召回→拼 context」逻辑，
        生成步改用 stream_chat_iter 逐 token yield。

        产出协议：
            每次 yield 一个 dict：
                type="delta"  -> 含 "text"（文本增量）
                type="done"   -> 含 "first_token_sec"、"usage"、"sources"、"rewritten_query"

        用法：
            for event in pipeline.answer_stream(query):
                if event["type"] == "delta":
                    print(event["text"], end="", flush=True)
                else:
                    print(event["first_token_sec"], event["usage"], event["sources"])
        """
        rewritten, sources, system, user = self._prepare(query)

        chat = self._ensure_chat()
        for event in chat.stream_chat_iter(
            system=system,
            user=user,
            temperature=settings.GENERATE_TEMPERATURE,
            timeout=settings.GENERATE_TIMEOUT,
        ):
            if event["type"] == "delta":
                yield {"type": "delta", "text": event["text"]}
            else:  # done
                sources_out = [
                    {"index": i, "text": s["text"], "meta": s["meta"], "score": s["score"]}
                    for i, s in enumerate(sources, start=1)
                ]
                yield {
                    "type": "done",
                    "first_token_sec": event["first_token_sec"],
                    "usage": event["usage"],
                    "sources": sources_out,
                    "rewritten_query": rewritten,
                }
