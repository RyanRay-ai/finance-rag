"""
评测报告生成器（gen_report.py）—— 阶段 6：从评测结果.json 生成 评测报告.md。

读取 eval/评测结果.json（由 run_eval.py 生成），产出可读的 Markdown 报告，
包含：
    1. 三组 × 四项指标对比表（召回率/可用率/token成本/首字延迟）。
    2. per-question 明细（每题在三组下命中与否、排第几位）。
    3. 每个数字的「怎么算的 + 复现命令」。
    4. 一组真实问答样例（问题、答案、引用来源）。

用法：
    python eval/gen_report.py            # 读取 eval/评测结果.json -> eval/评测报告.md
    python eval/gen_report.py --input x.json
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

# qwen4-max 官方单价（阿里云百炼，元/百万 tokens，原价）。
# 注：当前有限时 5 折优惠（输入 5 元、输出 15 元），这里按原价折算更稳妥，
#     报告里同时注明 5 折口径，保证数字可复现、可追问。
PRICE_INPUT_PER_M = 10.0     # 输入 10 元 / 百万 tokens
PRICE_OUTPUT_PER_M = 30.0    # 输出 30 元 / 百万 tokens
PRICE_INPUT_DISCOUNT = 5.0   # 5 折输入
PRICE_OUTPUT_DISCOUNT = 15.0 # 5 折输出

GROUPS_ORDER = ["纯向量", "双路召回", "双路+重排"]

# 与 run_eval.py 保持一致的三组统一口径（修复 Top-K 不一致 bug 后引入）
EVAL_TOP_K = 5          # 三组统一召回判定条数（Top-K）
EVAL_RECALL_POOL = 20   # 重排组召回候选池宽度（宽召回 → 窄精排），与 settings.RRF_TOP_N 对齐


def fmt_rate(r):
    if r is None:
        return "—"
    return f"{r*100:.1f}%"


def cost(prompt_tokens, completion_tokens, price_in, price_out):
    """按单价折算 token 成本（元）。"""
    return (prompt_tokens / 1e6) * price_in + (completion_tokens / 1e6) * price_out


def gen_report(data, out_path):
    groups = data["groups"]
    n = data["testset_size"]
    corpus = data["corpus_chunks"]
    top_k = data.get("top_k", 5)

    L = []
    a = L.append
    a("# 阶段 6 评测报告：财报 RAG 系统三组消融\n")
    a(f"> 生成时间：{data.get('generated_at', datetime.now().isoformat())}  ")
    a(f"> 语料规模：**{corpus}** 个 chunk（30 篇财报：金花股份 600080 × 13 + 同仁堂 600085 × 17）  ")
    a(f"> 测试集：**{n}** 条（A 精确术语题 10 + B 口语化改写题 10 + C 易混题 10）  ")
    a(f"> 召回判定 Top-K = **{top_k}**\n")

    # ------------------------------------------------------------------
    a("## 一、三组 × 四项指标对比表\n")
    a("| 配置 | 召回率 (Top-K) | 平均命中位次 | 可用率 | prompt tokens | completion tokens | 首字延迟均值 |")
    a("|---|---|---|---|---|---|---|")
    for gname in GROUPS_ORDER:
        g = groups.get(gname)
        if not g:
            continue
        r = g["recall"]
        u = g["usable"]
        t = g["token"]
        lat = g["latency"]
        rank = f"{r['mean_rank']}" if r["mean_rank"] is not None else "—"
        usable = fmt_rate(u["rate"])
        ft = f"{lat['first_token_avg_sec']}s" if lat["first_token_avg_sec"] is not None else "—"
        a(f"| {gname} | {fmt_rate(r['rate'])} ({r['hit']}/{r['total']}) | {rank} | {usable} ({u['hit']}/{u['total']}) | {t['prompt_tokens']} | {t['completion_tokens']} | {ft} |")

    # ------------------------------------------------------------------
    a("\n## 二、token 成本折算\n")
    a("模型：qwen4-max（阿里云百炼，OpenAI 兼容协议）。")
    a("单价：输入 **10 元/百万 tokens**、输出 **30 元/百万 tokens**（原价）；当前限时 5 折即输入 5 元、输出 15 元/百万 tokens。\n")
    a("| 配置 | prompt tokens | completion tokens | 总 tokens | 成本（原价） | 成本（5 折） |")
    a("|---|---|---|---|---|---|")
    for gname in GROUPS_ORDER:
        g = groups.get(gname)
        if not g:
            continue
        t = g["token"]
        total = t["total_tokens"]
        c_full = cost(t["prompt_tokens"], t["completion_tokens"], PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M)
        c_disc = cost(t["prompt_tokens"], t["completion_tokens"], PRICE_INPUT_DISCOUNT, PRICE_OUTPUT_DISCOUNT)
        a(f"| {gname} | {t['prompt_tokens']} | {t['completion_tokens']} | {total} | ¥{c_full:.4f} | ¥{c_disc:.4f} |")

    a("\n> 说明：token 数来自百炼 API 返回的 `usage` 字段（真实统计，非估算）。")
    a(f"> 三组均为 {n} 题 × 完整生成（含 query 改写），故 token 成本差异主要来自 prompt 长度（重排后送入生成的上下文不同）。\n")

    # ------------------------------------------------------------------
    a("\n## 三、per-question 明细（三组命中与否 + 位次）\n")
    a("| 题号 | 类别 | 问题 | 纯向量 | 双路召回 | 双路+重排 |")
    a("|---|---|---|---|---|---|")
    pq = data["per_question"]
    # 重建 per-question：pq 是 [{group, rows}]，按 group 顺序
    by_group = {g["group"]: g["rows"] for g in pq}
    for i in range(n):
        v = by_group["纯向量"][i]
        h = by_group["双路召回"][i]
        r = by_group["双路+重排"][i]
        def cell(x):
            if not x["recall_hit"]:
                return "漏"
            return f"#{x['recall_rank']}"
        q = v["question"]
        a(f"| {v['qid']} | {v['category']} | {q} | {cell(v)} | {cell(h)} | {cell(r)} |")

    a(f"\n> 「漏」表示关键术语未出现在 Top-{top_k}；「#N」表示关键术语首次出现的位置（1 起）。")
    a("> A 类：纯向量跑偏、双路兜底；B 类：靠 query 改写；C 类：靠 reranker 顶到最前。\n")

    # ------------------------------------------------------------------
    a("\n## 四、指标口径说明（每个数字怎么算、怎么复现）\n")

    a(f"### 4.1 召回率（Recall@K，K={top_k}）\n")
    a(f"- **怎么算**：对每题，取「召回（含重排）后的 Top-{top_k}」结果，按文本去重后，判断是否包含该题 `key_terms` 里的任一关键术语（精确子串匹配，归一化去千分位逗号）。命中题数 / 总题数。")
    a(f"- **为什么用术语不用数字**：财务数字藏在密集表格/长段落 chunk 里，术语与数字粘连、检索天然排不进 Top-{top_k}；术语 chunk 检索稳定，三组有区分度。数字的核对放在「可用率」层。")
    a("- **复现命令**：`python eval/run_eval.py --no-llm`（只跑检索层，不调 LLM）\n")

    a("### 4.2 可用率（Answer Usability）\n")
    a("- **怎么算**：LLM 生成答案后，判断是否「可用」——(1) 包含该题 `key_facts` 里的**全部**真实数字（归一化子串匹配）；(2) 无自相矛盾（关键事实为负值时，答案不得出现其正数绝对值）。可用题数 / 总题数。")
    a("- **客观性**：纯字符串匹配 + 负号一致性检查，不引入主观打分。")
    a("- **已知边界（如实说明）**：本判定只做「关键事实是否出现」，不做「LLM 是否正面作答」的语义判断。因此存在少数「答案罗列了关键数字、但措辞是『无法确认』」的情况被判可用（如审计机构题：答案列出『信永中和』但声明『未标明公司主体』）。这反映的是**字符串匹配口径的固有限度**，而非系统真的答对了——已在样例里如实保留，供追问时说明。")
    a("- **复现命令**：`python eval/run_eval.py`（完整跑，含 LLM 生成）\n")

    a("### 4.3 token 成本\n")
    a("- **怎么算**：累加百炼 API 每次调用返回的 `usage.prompt_tokens` / `usage.completion_tokens`（流式 `stream_options.include_usage` 提供），按 qwen4-max 单价折算。")
    a("- **复现命令**：`python eval/run_eval.py` 后看第二节表；单次调用可用 `python -c \"from orchestration.llm import DashScopeChat; print(DashScopeChat().chat('', 'hi', return_usage=True)[1])\"` 验证。\n")

    a("### 4.4 首字延迟（Time-to-First-Token）\n")
    a("- **怎么算**：流式调用（`stream:true`），从发出请求到收到第一个 token 的耗时（`time.perf_counter()` 计时）。多题取均值。")
    a("- **复现命令**：`python eval/run_eval.py` 后看第一节表；单次可用 `python -c \"from orchestration.llm import DashScopeChat; print(DashScopeChat().stream_chat('', 'hi')[1])\"`。\n")

    # ------------------------------------------------------------------
    a("\n## 五、真实问答样例（问题 → 答案 → 引用来源）\n")
    a("（完整 90 条问答见 `eval/评测明细.csv`；下面节选 4 条：2 条「答对」+ 2 条「检索不到数字」的正反对比。）\n")
    rr = by_group["双路+重排"]
    # 按「可用」优先排序展示：先可用，后不可用
    usable_rows = [r for r in rr if r.get("usable")]
    unusable_rows = [r for r in rr if not r.get("usable") and r.get("answer")]
    picks = usable_rows[:2] + unusable_rows[:2]
    for row in picks:
        a(f"### 样例 {row['qid']}（{row['category']} 类，{row['company']}，{'✅ 可用' if row['usable'] else '❌ 不可用'}）\n")
        a(f"**问题**：{row['question']}\n")
        a(f"**答案**（截断）：{row['answer'][:280]}\n")
        a(f"- 召回命中：{'是' if row['recall_hit'] else '否'}（位次 #{row['recall_rank']}）")
        a(f"- 可用：{'是' if row['usable'] else '否'}")
        a(f"- 首字延迟：{row['first_token_sec']}s，completion tokens：{row['completion_tokens']}\n")

    # ------------------------------------------------------------------
    # 从数据动态算三组召回率/位次/可用率，避免硬编码（修复「+40pp 虚标 / 重排打平」两处结论）
    gv = groups["纯向量"]; gh = groups["双路召回"]; gr = groups["双路+重排"]
    rv = gv["recall"]["rate"]; rh = gh["recall"]["rate"]; rr_ = gr["recall"]["rate"]
    mr_v = gv["recall"]["mean_rank"]; mr_h = gh["recall"]["mean_rank"]; mr_r = gr["recall"]["mean_rank"]
    uh = gh["usable"]["rate"]; ur = gr["usable"]["rate"]; uv = gv["usable"]["rate"]

    a("\n## 六、结论与诚实性说明\n")
    a("### 6.1 三组消融的真实结论（三组统一 Top-K，公平口径）\n")
    a(f"- **双路召回 vs 纯向量：召回率 {fmt_rate(rv)} → {fmt_rate(rh)}（+{(rh-rv)*100:.1f}pp）**。BM25 对「精确财务术语」的兜底作用显著——")
    a("  纯向量会把「归属于上市公司股东的净利润」跑偏到「扣除非经常性损益的净利润」等近义表述，BM25 用字符 bigram 精确匹配兜住了。")
    a(f"- **重排 vs 双路：召回率 {fmt_rate(rh)} → {fmt_rate(rr_)}（+{(rr_-rh)*100:.1f}pp）**。重排走「宽召回（RRF Top-{EVAL_RECALL_POOL}）→ 精排（Top-{EVAL_TOP_K}）」的生产语义，")
    a(f"  能把双路 Top-{EVAL_TOP_K} 之外、但 RRF 宽池里的正确答案顶回前 {EVAL_TOP_K}。同时**平均命中位次 {mr_h} → {mr_r}**（正确答案更靠前），C 类易混题上尤其明显。\n")

    a("### 6.2 最重要发现：可用率低 ≠ 系统烂，而是「数字藏在密集表格里检索不到」\n")
    a(f"可用率三组都偏低（{fmt_rate(uv)} / {fmt_rate(uh)} / {fmt_rate(ur)}），但这不是 LLM 生成质量的问题，而是检索层的真实短板：\n")
    a("- **能答对的题高度集中**：审计机构（信永中和/致同，题 8/9/18/19）、金花归母净利润（-42,890,580.25，题 2）——这些事实是**独立成句的文本**，能被检索到。")
    a("- **答不对的题是「数字藏在密集表格」**：营业收入/经营现金流/ROE/每股收益的具体值，在财报里是「术语 + 数字粘连」的密集表格 chunk（如 `净利润 166,883.45 142,733.49 142,581.17`），这类 chunk 在语义/关键词检索里都排不进 Top-5，LLM 拿到的只有「术语标题行」（如孤立的「基本每股收益（元/股）」），自然读不出数字，只能如实回答「参考资料中未找到具体数值」。")
    a("- **这正是财报 RAG 的真实难点**：召回「术语」容易，召回「承载数字的表格」难。这也是本项目下一步（阶段 7 或后续优化）最值得解决的方向——表格切分粒度优化 / 结构化解析。\n")

    a("### 6.3 测试集区分度自评（不硬凑）\n")
    # 动态统计各类别的区分度（不硬编码题号）
    n_a = n_b = n_c = 0
    n_a_gap = n_c_improve = n_b_miss = 0
    for i in range(n):
        v = by_group["纯向量"][i]; h = by_group["双路召回"][i]; r = by_group["双路+重排"][i]
        cat = v["category"]
        if cat == "A":
            n_a += 1
            if not v["recall_hit"] and h["recall_hit"]:
                n_a_gap += 1
        elif cat == "C":
            n_c += 1
            # 重排把正确答案顶得更靠前（位次数字更小），或双路漏但重排命中
            if r["recall_hit"] and (not h["recall_hit"] or (r["recall_rank"] is not None and h["recall_rank"] is not None and r["recall_rank"] < h["recall_rank"])):
                n_c_improve += 1
        elif cat == "B":
            n_b += 1
            if not v["recall_hit"] and not h["recall_hit"]:
                n_b_miss += 1
    a(f"- **A 类（精确术语）区分度充分**：{n_a} 题中 {n_a_gap} 题「纯向量漏、双路命中」，清晰拉开双路价值。")
    a(f"- **C 类（易混）区分度充分**：{n_c} 题中 {n_c_improve} 题在重排后命中位次前移（或双路漏而重排命中），体现 reranker 把正确答案顶到最前的价值。")
    a(f"- **B 类（口语化）区分度偏弱**：{n_b} 题中 {n_b_miss} 题在召回层三组都漏，因为 query 改写对「把口语补全成精确术语」的帮助有限，且口语化题对应的数字同样藏在表格里。已在明细中如实保留，未删题硬凑。\n")

    a("### 6.4 数据可靠性说明\n")
    a("- 所有数字来自真实运行：`python eval/run_eval.py`（含 LLM）+ `--no-llm`（纯检索）。")
    # 动态统计本次各组的生成失败题号（不硬编码）
    fail_lines = []
    for gname in GROUPS_ORDER:
        errs = [(r["qid"], r["error"]) for r in by_group[gname] if r.get("error")]
        if errs:
            fail_lines.append(f"{gname}组 {', '.join(f'题{q}({e.split(chr(58))[0]})' for q, e in errs)}")
        else:
            fail_lines.append(f"{gname}组 0 失败")
    a("- 生成失败（按「不可用」计，未重试掩盖）：" + "；".join(fail_lines) + "。")
    a("- token 成本按 qwen4-max 原价折算（输入 10 元/百万、输出 30 元/百万），当前限时 5 折则成本减半。")

    out_path.write_text("\n".join(L), encoding="utf-8")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None, help="评测结果 json 路径")
    args = ap.parse_args()
    out_dir = Path(__file__).resolve().parent
    in_path = Path(args.input) if args.input else out_dir / "评测结果.json"
    out_path = out_dir / "评测报告.md"
    data = json.loads(in_path.read_text(encoding="utf-8"))
    gen_report(data, out_path)
    print(f"已生成报告: {out_path}")


if __name__ == "__main__":
    main()
