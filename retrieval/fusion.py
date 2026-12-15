"""
RRF 融合模块（fusion.py）—— 双路召回结果的排序融合。

RRF（Reciprocal Rank Fusion）：
    对每条候选文档 d，融合得分 = Σ_{每个排序器 r} 1 / (k + rank_r(d))。
    其中 rank_r(d) 是文档在排序器 r 结果中的名次（从 1 开始），
    k 是平滑常数（常用 60），用于控制「名次靠前的优势」大小。

优点：
    * 无需归一化两路得分（BM25 得分与余弦相似度量纲完全不同，不能直接相加）。
    * 对「某一路召回不到、另一路召回高名次」的文档很友好。
"""

from typing import List, Dict, Tuple


def rrf_fusion(
    rank_lists: List[List[Tuple[float, dict]]],
    k: int = 60,
    top_n: int = 10,
) -> List[Tuple[float, dict]]:
    """
    对多路召回结果做 RRF 融合。

    参数：
        rank_lists  各路召回结果，每路是 [(score, chunk), ...]（已按各自得分降序）。
                    注意：score 在这里仅用于"同分时稳定排序"，RRF 只关心名次。
        k           RRF 平滑常数。
        top_n       融合后返回条数。

    返回：按 RRF 得分降序的 [(rrf_score, chunk)]。
    """
    # chunk -> RRF 得分。用 chunk 的 id 作为去重键（同一 chunk 可能被两路都召回）。
    # 优先用 id；id 缺失时退回用 text 作为键。
    score_map: Dict[str, float] = {}
    chunk_map: Dict[str, dict] = {}

    for rank_list in rank_lists:
        for rank, (_, chunk) in enumerate(rank_list, start=1):
            key = chunk.get("id") or chunk.get("text")
            if key is None:
                continue
            score_map[key] = score_map.get(key, 0.0) + 1.0 / (k + rank)
            chunk_map[key] = chunk

    # 按 RRF 得分降序，取 top_n
    ranked = sorted(score_map.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [(score, chunk_map[key]) for key, score in ranked]
