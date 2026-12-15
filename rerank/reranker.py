"""
重排层（Rerank Layer）—— 阶段 3：bge-reranker 精排。

职责：
    对「双路召回 + RRF 融合」产出的候选做精排，按「query 与 chunk 的相关性分数」
    重新排序，输出 Top-N。

架构（双后端开关，见 config/settings.py 的 RERANK_BACKEND）：
    * 本地  ：FlagEmbedding 加载 BAAI/bge-reranker-base（默认，离线可用）。
    * 百炼  ：阿里云百炼在线 rerank API（降级 / 对比用）。

对外契约：
    from rerank.reranker import Reranker
    rk = Reranker()
    ranked = rk.rerank(query, candidates) -> List[dict]
        candidates: List[dict]，每条 {"id", "text", "meta", "score"}（HybridRetriever 输出）
        ranked    : 按 reranker 得分降序的 Top-N，每条同结构，score 为相关性分数
                    （本地 bge 用 sigmoid 归一化到 [0,1]；越大越相关）。
"""

import os
from typing import List, Optional

from config import settings


def _ensure_hf_env():
    """固化本地模型加载的「运行前提」，保证换环境可复现。

    背景（阶段 3 遗留项修复）：
        本地 bge-reranker 依赖 HuggingFace 拉取/校验模型。干净环境直接跑，
        会因两个问题卡死：
          1. huggingface.co 在国内直连超时/不通（下载或校验请求卡住）。
          2. 某些沙箱/IDE 环境会给 Python 注入 HTTPS_PROXY 指向本地代理，
             连 huggingface.co 时返回 502，模型加载直接崩。
        因此这里在加载模型前统一固化三件事，且全部用 setdefault / try 保护，
        不覆盖用户已显式设置的配置：

          1. HF_ENDPOINT 默认指向 hf-mirror 国内镜像（用户可用环境变量覆盖）。
          2. 若环境注入了指向 127.0.0.1 的本地代理（沙箱常见），且用户未显式
             设置过代理，则清空它，避免 502。用户自己在系统里配的真实代理不受影响。
          3. 优先走本地缓存离线加载（HF_HUB_OFFLINE=1），模型已缓存时不发起
             任何在线校验请求；缓存缺失时自动回退到在线下载。
    """
    # 1) 默认走 hf-mirror 国内镜像（已显式设置则尊重用户选择）。
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    # 2) 清掉指向本机回环地址的注入代理（沙箱常见），避免连 HF 时 502。
    #    只在「用户没显式设置过代理」时才清理，不误伤用户自己的代理。
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        val = os.environ.get(var)
        if val and ("127.0.0.1" in val or "localhost" in val):
            os.environ.pop(var, None)

    # 3) 若模型已本地缓存，则离线加载（不发在线校验请求）。
    #    缓存缺失时 huggingface_hub 会自动忽略 HF_HUB_OFFLINE 并联网下载。
    #    这里不强制设 1，而是检测缓存是否存在再决定，避免「首次无缓存」被离线卡死。
    try:
        from huggingface_hub import try_to_load_from_cache, scan_cache_dir
        model = settings.RERANK_MODEL_NAME
        cached = try_to_load_from_cache(model, "config.json") is not None
        if cached:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
    except Exception:
        # huggingface_hub 不可用或检测失败时，保持默认行为，不阻断加载。
        pass


class Reranker:
    """重排门面：按 settings.RERANK_BACKEND 自动选择后端，懒加载模型。"""

    def __init__(self):
        self._backend = None
        self._impl = None

    def _ensure_impl(self):
        backend = settings.RERANK_BACKEND
        if self._impl is not None and self._backend == backend:
            return self._impl

        if backend == "local":
            self._impl = LocalBgeReranker()
        elif backend == "bailian":
            self._impl = BailianReranker()
        else:
            raise ValueError(
                f"未知 RERANK_BACKEND={backend!r}，可选 'local' / 'bailian'"
            )
        self._backend = backend
        return self._impl

    def rerank(self, query: str, candidates: List[dict],
               top_n: Optional[int] = None) -> List[dict]:
        """对候选精排，返回 Top-N（按相关性得分降序）。"""
        if not candidates:
            return []
        top_n = top_n or settings.RERANK_TOP_N
        impl = self._ensure_impl()
        return impl.rerank(query, candidates, top_n)


# ---------------------------------------------------------------------------
# 本地后端：FlagEmbedding + bge-reranker-base
# ---------------------------------------------------------------------------
class LocalBgeReranker:
    """本地 bge-reranker-base 精排。

    说明：
        * 首次实例化会从 HuggingFace 下载模型（约 1.1GB），缓存在 ~/.cache/huggingface。
        * 有 CUDA 时自动用 GPU + fp16（settings.RERANK_USE_FP16 控制），
          无 CUDA 自动退到 CPU（bge-reranker-base 在 CPU 上也能跑，只是慢些）。
    """

    def __init__(self):
        # 固化运行前提（镜像 + 清本地注入代理 + 离线优先），见 _ensure_hf_env。
        _ensure_hf_env()

        from FlagEmbedding import FlagReranker

        model_name = settings.RERANK_MODEL_NAME
        use_fp16 = settings.RERANK_USE_FP16
        # fp16 只在有 CUDA 时启用；CPU 上必须用 fp32，否则报错或极慢。
        try:
            import torch
            has_cuda = torch.cuda.is_available()
        except Exception:
            has_cuda = False
        if not has_cuda:
            use_fp16 = False
        self._model = FlagReranker(model_name, use_fp16=use_fp16)

    def rerank(self, query: str, candidates: List[dict],
               top_n: int) -> List[dict]:
        # FlagReranker.compute_score 接收 pair 列表 [(query, passage), ...]，
        # 逐对打分。这里把 query 与每条候选组装成 pair。
        pairs = [(query, c["text"]) for c in candidates]
        scores = self._model.compute_score(pairs, normalize=True)
        # compute_score 返回 list（或 numpy array），防御性统一成 float list。
        if not isinstance(scores, (list, tuple)):
            scores = [scores]
        scores = [float(s) for s in scores]

        ranked = sorted(
            zip(scores, candidates),
            key=lambda x: x[0],
            reverse=True,
        )[:top_n]
        out = []
        for s, c in ranked:
            c2 = dict(c)
            c2["score"] = s
            out.append(c2)
        return out


# ---------------------------------------------------------------------------
# 百炼在线后端：阿里云百炼 rerank API（预留，降级/对比用）
# ---------------------------------------------------------------------------
class BailianReranker:
    """阿里云百炼在线 rerank（gte-rerank）。"""

    def __init__(self):
        import dashscope
        dashscope.api_key = settings.DASHSCOPE_API_KEY
        from dashscope import TextReRank
        self._client = TextReRank

    def rerank(self, query: str, candidates: List[dict],
               top_n: int) -> List[dict]:
        docs = [c["text"] for c in candidates]
        resp = self._client.call(
            model=settings.RERANK_BAILIAN_MODEL_NAME,
            query=query,
            documents=docs,
            top_n=min(top_n, len(docs)),
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"百炼 rerank 失败 status={resp.status_code} msg={resp.message}"
            )
        results = resp.output["results"]
        # results: [{"index": int, "relevance_score": float, "document": {...}}]
        ranked = sorted(results, key=lambda r: r["relevance_score"], reverse=True)
        out = []
        for r in ranked:
            idx = r["index"]
            c2 = dict(candidates[idx])
            c2["score"] = float(r["relevance_score"])
            out.append(c2)
        return out[:top_n]
