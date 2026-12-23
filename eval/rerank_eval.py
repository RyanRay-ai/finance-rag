"""
评测脚本（rerank_eval.py）—— 阶段 3：双路+重排 vs 双路 的命中率对比。

背景：
    阶段 2 的双路召回（BM25+向量+RRF）在 15 个样例问题上已达 100% 命中。
    阶段 3 加了 bge-reranker 精排，本脚本回答改造书里的验收问题：
        「加重排后，命中率/准确率比只做双路召回提升了吗？」

评测方法（与阶段 2 recall.py 一致，保证可对比）：
    1. 复用同一批 TEST_CASES（15 个样例问题 + 标准答案关键词）。
    2. 对每个问题分别跑「双路(RRF)」和「双路+重排」两条链路。
    3. 结果按「独特文本」去重后判断是否命中关键词。
    4. 命中率 = 命中问题数 / 总问题数。

诚实性说明（重要）：
    阶段 2 双路已经是 100%。重排的作用是「把最相关的排到最前面」，
    而不是「补回双路漏掉的命中」——重排只对双路已召回的候选重新排序，
    不改变候选集合，所以它无法把一个「双路没召回」的 chunk 变出来。
    因此本脚本额外输出两个更有区分度的指标：
        * 首条命中率（Top-1 是否命中）：衡量重排是否把正确答案顶到第一。
        * 平均命中位置（命中关键词的 chunk 平均排第几）：越小说明越靠前。
    如果 15 题上这两个指标也打平，说明这个测试集对重排的区分度不足，
    需要如实在结论里说明，而不是硬凑「提升」。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from retrieval.retriever import HybridRetriever
from rerank.reranker import Reranker

# 复用阶段 2 的 15 个样例问题（保持一致，便于对比）。
from eval.recall import TEST_CASES


def dedup_texts(hits):
    """按 text 去重，返回去重后的 hit 列表（保留第一次出现）。"""
    seen = set()
    out = []
    for h in hits:
        t = h["text"].strip()
        if t and t not in seen:
            seen.add(t)
            out.append(h)
    return out


def hit_keywords(text, keywords):
    return any(kw in text for kw in keywords)


def first_hit_rank(hits, keywords):
    """返回第一个命中关键词的 chunk 在列表中的位置（1 起）；未命中返回 None。"""
    for i, h in enumerate(hits, start=1):
        if hit_keywords(h["text"], keywords):
            return i
    return None


def main():
    top_k = settings.RERANK_TOP_N  # 精排后输出条数
    print(f"加载双路检索器（BM25 + 向量，RRF k={settings.RRF_K}）...")
    r = HybridRetriever()
    print(f"语料 chunk 数: {len(r._chunks)}")

    if settings.ENABLE_RERANK:
        print(f"加载重排器（backend={settings.RERANK_BACKEND}, "
              f"model={settings.RERANK_MODEL_NAME}）...")
        rk = Reranker()
        # 触发一次模型加载（首次下载/加载模型耗时集中在这里）
        _ = rk.rerank("预热", [{"id": "x", "text": "预热", "meta": {}, "score": 0.0}])
        print("重排器就绪。\n")
    else:
        rk = None
        print("重排已禁用（ENABLE_RERANK=False），跳过。\n")

    total = len(TEST_CASES)
    hybrid_hits = 0
    rerank_hits = 0
    top1_hybrid = 0
    top1_rerank = 0
    rank_sum_hybrid = 0
    rank_sum_rerank = 0
    rank_cnt_hybrid = 0
    rank_cnt_rerank = 0

    rows = []
    for tc in TEST_CASES:
        q = tc["question"]
        kws = tc["keywords"]

        # 双路 RRF（阶段 2 基线）
        hyb = dedup_texts(r.search(q, top_n=top_k))
        hyb_hit = any(hit_keywords(h["text"], kws) for h in hyb)
        hyb_rank = first_hit_rank(hyb, kws)

        # 双路 + 重排（阶段 3）
        if rk is not None:
            # 候选池宽度与生产链路对齐：RRF 融合取 settings.RRF_TOP_N 条，
            # 重排再从中精排 top_k 条。
            candidates = r.search(q, top_n=settings.RRF_TOP_N)
            rr = dedup_texts(rk.rerank(q, candidates, top_n=top_k))
            rr_hit = any(hit_keywords(h["text"], kws) for h in rr)
            rr_rank = first_hit_rank(rr, kws)
        else:
            rr = hyb
            rr_hit = hyb_hit
            rr_rank = hyb_rank

        hybrid_hits += hyb_hit
        rerank_hits += rr_hit
        if hyb_rank == 1:
            top1_hybrid += 1
        if rr_rank == 1:
            top1_rerank += 1
        if hyb_rank is not None:
            rank_sum_hybrid += hyb_rank
            rank_cnt_hybrid += 1
        if rr_rank is not None:
            rank_sum_rerank += rr_rank
            rank_cnt_rerank += 1

        rows.append((q, hyb_hit, rr_hit, hyb_rank, rr_rank))

    print(f"{'问题':<24} {'双路命中':<9} {'重排命中':<9} {'双路位次':<9} {'重排位次':<9}")
    print("-" * 64)
    for q, hh, rh, hr, rr_ in rows:
        print(f"{q:<24} {'✓' if hh else '✗':<9} {'✓' if rh else '✗':<9} "
              f"{str(hr):<9} {str(rr_):<9}")

    print("-" * 64)
    print(f"\n=== 命中率（Top-N={top_k}）===")
    print(f"双路        : {hybrid_hits}/{total} = {hybrid_hits/total*100:.1f}%")
    print(f"双路+重排   : {rerank_hits}/{total} = {rerank_hits/total*100:.1f}%")

    print(f"\n=== 首条命中率（Top-1 是否命中）===")
    print(f"双路        : {top1_hybrid}/{total} = {top1_hybrid/total*100:.1f}%")
    print(f"双路+重排   : {top1_rerank}/{total} = {top1_rerank/total*100:.1f}%")

    print(f"\n=== 平均命中位次（越小越靠前）===")
    if rank_cnt_hybrid:
        print(f"双路        : 平均第 {rank_sum_hybrid/rank_cnt_hybrid:.2f} 位")
    if rank_cnt_rerank:
        print(f"双路+重排   : 平均第 {rank_sum_rerank/rank_cnt_rerank:.2f} 位")

    print("\n注：重排只对双路已召回的候选重新排序，不改变候选集合，")
    print("    因此它无法补回双路漏掉的命中；其价值体现在「把最相关的顶到前面」。")
    print("    若命中率/首条命中率均打平，说明本测试集对重排的区分度不足。")


if __name__ == "__main__":
    main()
