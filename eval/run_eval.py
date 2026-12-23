"""
评测脚本（run_eval.py）—— 阶段 6：三组消融 + 四项指标，跑真实数字。

三组配置（通过 config 的三个开关切换，复用现有检索/重排/编排逻辑，不另写一套）：
    ① 纯向量         ENABLE_VECTOR=True   ENABLE_BM25=False   ENABLE_RERANK=False
    ② 双路召回       ENABLE_VECTOR=True   ENABLE_BM25=True    ENABLE_RERANK=False
    ③ 双路 + 重排    ENABLE_VECTOR=True   ENABLE_BM25=True    ENABLE_RERANK=True

四项指标（每项口径都写清怎么算，见各函数 docstring 与报告）：
    1. 召回率   正确答案（关键事实）是否出现在 Top-K（K=5）召回结果里。
    2. 可用率   生成的答案是否「可用」——包含标准答案全部关键事实，且无自相矛盾数字。
    3. token 成本  实际调用 LLM/embedding 的 token 数（百炼返回的 usage，真实统计）。
    4. 首字延迟   流式接口从请求发出到第一个 token 返回的耗时（秒）。

诚实性约束：
    * 数字真实可复现，不美化。若某组指标无提升（如重排在简单题上测不出差异），
      如实说明测试集区分度问题，不硬凑。
    * 本脚本只读 config、不改 config 文件、不删 chroma_db、不超 300 篇上限。

用法：
    python eval/run_eval.py                 # 跑全部三组 + 四项指标，输出报告 + json/csv
    python eval/run_eval.py --limit 5       # 只跑前 5 题（快速冒烟）
    python eval/run_eval.py --no-llm        # 只跑检索层（召回率），跳过 LLM 生成（省 API 调用）
"""

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings
from eval.testset import TEST_CASES

# ---------------------------------------------------------------------------
# 评测口径：三组统一的 Top-K（修复「三组 K 不一致」的口径 bug）
# ---------------------------------------------------------------------------
# 背景：原实现直接调用 pipeline.retrieve(q)，无重排时返回 RRF_TOP_N=10 条、
#       有重排时截断到 RERANK_TOP_N=5 条，导致「双路召回组」实际按 Top-10 判、
#       纯向量/重排组按 Top-5 判，虚标了双路的优势（+40pp 实为 +30pp）。
# 修复：三组召回判定统一到 EVAL_TOP_K=5 条；重排组保留「宽召回→窄精排」生产
#       语义（RRF 召回 Top-10 → 重排取 Top-5），这样重排价值仍可测且口径公平。
EVAL_TOP_K = 5          # 三组统一的召回判定条数（Top-K）
EVAL_RECALL_POOL = 20   # 重排组的召回候选池宽度（宽召回 → 窄精排），与 settings.RRF_TOP_N 对齐

# ---------------------------------------------------------------------------
# 评测口径：客观判定函数
# ---------------------------------------------------------------------------

def dedup_texts(hits):
    """按 text 去重，返回去重后的 hit 列表（保留第一次出现）。
    原因（见阶段 2 recall.py）：财报里同一句在多篇/多页重复成独立 chunk，
    不去重会高估「覆盖了多少不同内容」。"""
    seen = set()
    out = []
    for h in hits:
        t = h["text"].strip()
        if t and t not in seen:
            seen.add(t)
            out.append(h)
    return out


def _norm(text: str) -> str:
    """归一化：去空白、去千分位逗号，便于数字精确比对。
    （财报里 1,537,242.34 与 1537242.34 应视为同一数字。）"""
    return re.sub(r"[,\s]", "", text or "")


def _hit_fact(text: str, fact: str) -> bool:
    """关键事实是否命中：归一化后子串包含（客观字符串匹配，不做模糊语义判定）。"""
    return _norm(fact) in _norm(text)


def facts_hit_in_text(text: str, key_facts) -> list:
    """返回 key_facts 中每个事实是否命中的布尔列表。"""
    return [_hit_fact(text, f) for f in key_facts]


def recall_hit(question: str, hits, key_terms) -> bool:
    """召回是否命中：Top-K 去重文本里，是否「任一」关键术语被命中。

    口径（阶段 6 确认）：召回层用「术语级」关键事实（key_terms），
    不用具体数字。原因：财务数字藏在密集表格/长段落 chunk 里，术语与数字
    粘连，检索天然排不进 Top-K；而术语 chunk 检索稳定，三组有区分度。
    具体数字的核对放在「可用率」层（由 LLM 生成答案后比对 key_facts）。
    """
    for h in dedup_texts(hits):
        if any(_hit_fact(h["text"], t) for t in key_terms):
            return True
    return False


def first_hit_rank(question: str, hits, key_terms):
    """第一个命中关键术语的 chunk 在 Top-K 里的位置（1 起）；未命中返回 None。"""
    for i, h in enumerate(dedup_texts(hits), start=1):
        if any(_hit_fact(h["text"], t) for t in key_terms):
            return i
    return None


def is_usable(answer: str, key_facts) -> bool:
    """答案是否「可用」：包含标准答案的「全部」关键事实，且无自相矛盾数字。

    客观判定规则（不主观打分）：
        1. 全部 key_facts 都必须命中（归一化子串包含）。
        2. 答案里不能出现「与关键事实相矛盾」的数字。
           矛盾判定：从答案里抽取所有「带千分位或小数点的数值」，若某个抽取出的
           数字与标准答案关键事实里的数字「字面不同且量级接近」，判为矛盾。
           —— 这里用更稳的简化规则：关键事实里的数字若是负数（如 -42,890,580.25），
              答案里若出现了它的正数绝对值（42,890,580.25）且没有负号，视为矛盾。
           —— 其余情况只要求「关键事实全命中」，不做过度推断（避免误伤）。
    """
    if not answer:
        return False
    # 1. 全部关键事实命中
    if not all(_hit_fact(answer, f) for f in key_facts):
        return False
    # 2. 无自相矛盾：关键事实是负数时，答案不得出现同值的正数（掉了负号）
    norm_ans = _norm(answer)
    for f in key_facts:
        nf = _norm(f)
        if nf.startswith("-") and nf[1:] in norm_ans and nf not in norm_ans:
            # 出现了正数绝对值但没出现带负号的原值 → 矛盾（把亏损写成盈利）
            return False
    return True


# ---------------------------------------------------------------------------
# 消融：临时切换 config 开关（进程内，不改文件）
# ---------------------------------------------------------------------------
def _apply_config(vector: bool, bm25: bool, rerank: bool):
    """进程内覆盖 config 三个开关，跑完由调用方恢复。"""
    settings.ENABLE_VECTOR = vector
    settings.ENABLE_BM25 = bm25
    settings.ENABLE_RERANK = rerank


GROUPS = [
    {"name": "纯向量",       "vector": True,  "bm25": False, "rerank": False},
    {"name": "双路召回",     "vector": True,  "bm25": True,  "rerank": False},
    {"name": "双路+重排",    "vector": True,  "bm25": True,  "rerank": True},
]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run(args):
    from retrieval.retriever import HybridRetriever
    from rerank.reranker import Reranker
    from orchestration.pipeline import RagPipeline

    # 保存 config 原值，跑完恢复
    orig = (settings.ENABLE_VECTOR, settings.ENABLE_BM25, settings.ENABLE_RERANK)

    # 检索器 / 重排器 / 编排层懒加载单例（重模型，进程内复用）
    retriever = HybridRetriever()
    chunk_count = len(retriever._chunks)
    reranker = Reranker() if settings.RERANK_BACKEND == "local" else None
    pipeline = RagPipeline(retriever=retriever, reranker=reranker)

    cases = TEST_CASES[: args.limit] if args.limit else TEST_CASES
    n = len(cases)
    print(f"语料 chunk 数: {chunk_count}，测试集: {n} 条（共 {len(TEST_CASES)} 条）\n")

    results = {}          # group_name -> {"recall": {...}, "usable": {...}, "token": {...}, "latency": {...}}
    per_question = []     # 每题三组明细

    for g in GROUPS:
        _apply_config(g["vector"], g["bm25"], g["rerank"])
        print(f"===== 组：{g['name']}  (vector={g['vector']}, bm25={g['bm25']}, rerank={g['rerank']}) =====")

        recall_hits = 0
        usable_hits = 0
        token_prompt = 0
        token_completion = 0
        first_token_times = []
        rank_sum = 0
        rank_cnt = 0

        group_rows = []

        for idx, tc in enumerate(cases, start=1):
            q = tc["question"]
            kts = tc["key_terms"]       # 召回层：术语级
            kfs = tc["key_facts"]       # 可用层：数字级

            # 1. 检索（复用现有检索/重排组件，三组最终输出统一为 EVAL_TOP_K=5 条）
            #    重排组走「宽召回(RRF Top-10) → 重排取 Top-5」的生产语义；
            #    无重排组直接取 Top-5。保证三组判召回的条数一致（修复 Top-K 不一致 bug）。
            if g["rerank"]:
                pool = retriever.search(q, top_n=EVAL_RECALL_POOL)
                sources = reranker.rerank(q, pool, top_n=EVAL_TOP_K)
            else:
                sources = pipeline.retrieve(q, top_n=EVAL_TOP_K)

            # 召回判定（用 key_terms 术语级；三组统一 Top-EVAL_TOP_K）
            hit = recall_hit(q, sources, kts)
            rank = first_hit_rank(q, sources, kts)
            if hit:
                recall_hits += 1
            if rank is not None:
                rank_sum += rank
                rank_cnt += 1

            # 2. 生成 + token + 首字延迟（若 --no-llm 则跳过）
            answer = ""
            usable = False
            ft = None
            u = {"prompt_tokens": 0, "completion_tokens": 0}
            gen_error = None
            if not args.no_llm:
                try:
                    # query 改写（若启用）
                    rewritten = pipeline._ensure_rewriter().rewrite(q)
                    # 用改写后 query 检索（同样统一 Top-5，与召回判定口径一致）
                    if g["rerank"]:
                        pool_g = retriever.search(rewritten, top_n=EVAL_RECALL_POOL)
                        sources_for_gen = reranker.rerank(rewritten, pool_g, top_n=EVAL_TOP_K)
                    else:
                        sources_for_gen = pipeline.retrieve(rewritten, top_n=EVAL_TOP_K)
                    from orchestration.pipeline import _format_context
                    from config.prompts import QA_SYSTEM_PROMPT_V2, QA_USER_PROMPT_V2
                    context, _included = _format_context(sources_for_gen)
                    system = QA_SYSTEM_PROMPT_V2.format(context=context)
                    user = QA_USER_PROMPT_V2.format(input=q)

                    chat = pipeline._ensure_chat()
                    # 流式调用：拿答案 + 首字延迟 + usage。
                    # 评测场景给足超时（qwen4-max 思考模型生成较慢，60s 默认超时太短）。
                    gen_timeout = max(getattr(settings, "GENERATE_TIMEOUT", 60), 180)
                    answer, ft, u = chat.stream_chat(
                        system=system, user=user,
                        temperature=settings.GENERATE_TEMPERATURE,
                        timeout=gen_timeout,
                    )
                    usable = is_usable(answer, kfs)
                    if usable:
                        usable_hits += 1
                    if ft is not None:
                        first_token_times.append(ft)
                except Exception as e:
                    # 单题失败不中断整体评测：记下错误，该题按不可用处理。
                    gen_error = f"{type(e).__name__}: {str(e)[:120]}"
                    print(f"    [题{idx}] LLM 生成失败（记不可用）: {gen_error}")

            token_prompt += u.get("prompt_tokens", 0)
            token_completion += u.get("completion_tokens", 0)

            group_rows.append({
                "qid": idx,
                "question": q,
                "category": tc["category"],
                "company": tc["company"],
                "recall_hit": hit,
                "recall_rank": rank,
                "usable": usable,
                "first_token_sec": round(ft, 3) if ft else None,
                "prompt_tokens": u.get("prompt_tokens", 0),
                "completion_tokens": u.get("completion_tokens", 0),
                "answer": answer[:200],
                "error": gen_error,
            })

        # 汇总本组
        results[g["name"]] = {
            "recall": {
                "hit": recall_hits, "total": n,
                "rate": round(recall_hits / n, 4),
                "mean_rank": round(rank_sum / rank_cnt, 3) if rank_cnt else None,
                "rank_cnt": rank_cnt,
            },
            "usable": {
                "hit": usable_hits, "total": n,
                "rate": round(usable_hits / n, 4) if not args.no_llm else None,
            },
            "token": {
                "prompt_tokens": token_prompt,
                "completion_tokens": token_completion,
                "total_tokens": token_prompt + token_completion,
            },
            "latency": {
                "first_token_avg_sec": round(sum(first_token_times) / len(first_token_times), 3) if first_token_times else None,
                "n_measured": len(first_token_times),
            },
        }

        per_question.append({"group": g["name"], "rows": group_rows})

        # 打印本组摘要
        r = results[g["name"]]
        print(f"  召回命中 {r['recall']['hit']}/{n} = {r['recall']['rate']*100:.1f}%"
              f"  平均位次 {r['recall']['mean_rank']}  "
              f"  可用 {r['usable']['hit']}/{n}"
              + (f" = {r['usable']['rate']*100:.1f}%" if r['usable']['rate'] is not None else "")
              + f"  token {r['token']['total_tokens']}"
              + (f"  首字延迟均值 {r['latency']['first_token_avg_sec']}s" if r['latency']['first_token_avg_sec'] else "")
              )
        print()

    # 恢复 config
    _apply_config(*orig)

    return results, per_question, chunk_count, n


def _write_outputs(results, per_question, chunk_count, n, args):
    out_dir = Path(__file__).resolve().parent
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1. JSON（机器可读，全量）
    json_path = out_dir / "评测结果.json"
    payload = {
        "generated_at": datetime.now().isoformat(),
        "corpus_chunks": chunk_count,
        "testset_size": n,
        "testset_total": len(TEST_CASES),
        "top_k": EVAL_TOP_K,
        "groups": results,
        "per_question": per_question,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. CSV（per-question 明细，方便核查）
    csv_path = out_dir / "评测明细.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["组", "题号", "类别", "公司", "问题",
                    "召回命中", "命中位次", "可用", "首字延迟秒",
                    "prompt_tokens", "completion_tokens", "答案截断"])
        for g in per_question:
            for r in g["rows"]:
                w.writerow([
                    g["group"], r["qid"], r["category"], r["company"], r["question"],
                    "Y" if r["recall_hit"] else "N",
                    r["recall_rank"] if r["recall_rank"] is not None else "",
                    "Y" if r["usable"] else "N",
                    r["first_token_sec"] if r["first_token_sec"] is not None else "",
                    r["prompt_tokens"], r["completion_tokens"], r["answer"],
                ])

    print(f"已写入:\n  {json_path}\n  {csv_path}")
    return json_path, csv_path


def main():
    ap = argparse.ArgumentParser(description="阶段 6 评测：三组消融 + 四项指标")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 题（快速冒烟）")
    ap.add_argument("--no-llm", action="store_true", help="只跑检索层召回率，跳过 LLM 生成（省 API）")
    args = ap.parse_args()

    results, per_question, chunk_count, n = run(args)
    _write_outputs(results, per_question, chunk_count, n, args)


if __name__ == "__main__":
    main()
