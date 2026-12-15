"""
评测脚本（recall.py）—— 阶段 2：双路召回 vs 纯向量 的召回命中率对比。

背景：
    阶段 3 才做重排、阶段 6 才做完整测试集。本脚本是阶段 2 的「临时验收」，
    用几个手工样例问题，客观回答改造书里的验收问题：
        「双路召回和纯向量相比，召回命中率提升了多少？」

评测方法（客观、可复现）：
    1. 每个样例问题定义一组「标准答案关键词」（财报里该问题应命中的内容特征）。
    2. 分别用「纯向量」和「双路(RRF)」召回 Top-K。
    3. 对召回结果按「独特文本」去重（财报里同一句在多篇/多页重复，重复命中只算 1 次），
       判断去重后的文本里，是否有命中「标准答案关键词」的 chunk。
    4. 命中率 = 命中的问题数 / 问题总数（这里对多关键词问题，任一关键词命中即算该问题命中）。

说明：
    * 关键词是人工依据财报内容设定的"ground truth 特征"，不是靠检索结果反推，
      因此是客观的（换任何人跑同一脚本结果一致）。
    * 之所以对文本去重，是因为纯向量召回会被大量重复文本占满 Top-K，
      若不按去重计数，会高估"覆盖了多少不同内容"。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from retrieval.retriever import HybridRetriever


# 样例问题 -> 标准答案关键词（命中任一词即算该问题"召回命中"）。
#
# 关键词设定原则（保证客观、可复现、有区分度）：
#   1. 关键词是财报里「真实存在」的精确财务术语（已实测确认在语料中大量出现），
#      换任何人跑本脚本结果一致，不依赖检索结果反推。
#   2. 包含两类问题，覆盖双路召回的两类价值：
#      (a) 精确术语类：query 本身即术语，纯向量可能"跑偏"到近义表述，BM25 精确兜底。
#      (b) 口语化改写类：query 与术语字面不同（同义改写），纯向量较难命中，
#          BM25 的关键词仍能兜底部分（如「赚了多少钱」含「钱」无济于事，
#          但「净利润多少」「股东是谁」这类含关键词的改写，BM25 能兜）。
#   3. 判断口径严格：召回文本必须「包含」该精确关键词才算命中
#      （不做模糊语义判定，避免主观）。
TEST_CASES = [
    # 精确术语类
    {"question": "营业收入", "keywords": ["营业收入"]},
    {"question": "股东情况", "keywords": ["股东情况", "股份变动及股东情况", "前十大股东"]},
    {"question": "主要会计数据", "keywords": ["主要会计数据", "主要财务数据"]},
    {"question": "归属于上市公司股东的净利润", "keywords": ["归属于上市公司股东的净利润"]},
    {"question": "经营活动产生的现金流量净额", "keywords": ["经营活动产生的现金流量净额"]},
    {"question": "基本每股收益", "keywords": ["基本每股收益"]},
    {"question": "加权平均净资产收益率", "keywords": ["加权平均净资产收益率"]},
    {"question": "应收账款", "keywords": ["应收账款"]},
    {"question": "存货", "keywords": ["存货"]},
    {"question": "商誉", "keywords": ["商誉"]},
    # 口语化 / 同义改写类（query 与术语字面不同）
    {"question": "公司赚了多少钱", "keywords": ["归属于上市公司股东的净利润", "净利润"]},
    {"question": "公司的股东都有谁", "keywords": ["前十大股东", "股东情况", "股东名称"]},
    {"question": "经营现金流是多少", "keywords": ["经营活动产生的现金流量净额"]},
    {"question": "每股能赚多少", "keywords": ["基本每股收益"]},
    {"question": "公司有多少存款和现金", "keywords": ["货币资金"]},
]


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


def hit_keywords(text: str, keywords) -> bool:
    return any(kw in text for kw in keywords)


def eval_recall(retriever, top_k: int = 10):
    """分别测纯向量 / 双路召回，返回命中统计。"""
    vec_hits = 0
    hybrid_hits = 0
    rows = []

    for tc in TEST_CASES:
        q = tc["question"]
        kws = tc["keywords"]

        # 纯向量
        vec = dedup_texts(retriever.search_vector_only(q, top_k=top_k))
        vec_hit = any(hit_keywords(h["text"], kws) for h in vec)

        # 双路
        hyb = dedup_texts(retriever.search(q, top_n=top_k))
        hyb_hit = any(hit_keywords(h["text"], kws) for h in hyb)

        vec_hits += vec_hit
        hybrid_hits += hyb_hit
        rows.append((q, vec_hit, hyb_hit, len(vec), len(hyb)))

    return vec_hits, hybrid_hits, rows


def main():
    top_k = 10
    print(f"加载双路检索器（BM25 + 向量，RRF k={settings.RRF_K}）...")
    r = HybridRetriever()
    print(f"语料 chunk 数: {len(r._chunks)}，Top-K = {top_k}\n")

    vec_hits, hyb_hits, rows = eval_recall(r, top_k=top_k)
    total = len(TEST_CASES)

    print(f"{'问题':<24} {'纯向量':<8} {'双路':<6} {'纯向量独特文本':<12} {'双路独特文本':<12}")
    print("-" * 70)
    for q, vh, hh, vn, hn in rows:
        print(f"{q:<24} {'✓' if vh else '✗':<8} {'✓' if hh else '✗':<6} {vn:<12} {hn:<12}")

    print("-" * 70)
    print(f"\n纯向量命中: {vec_hits}/{total} = {vec_hits/total*100:.1f}%")
    print(f"双路命中  : {hyb_hits}/{total} = {hyb_hits/total*100:.1f}%")
    print(f"提升      : {hyb_hits - vec_hits} 个问题，命中率 +{(hyb_hits-vec_hits)/total*100:.1f} 个百分点")


if __name__ == "__main__":
    main()
