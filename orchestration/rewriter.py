"""
query 改写节点（rewriter.py）—— 阶段 4 新增。

职责：
    把用户口语化问题改写成更适合检索的表述，例如：
      「这公司赚了多少钱」→ 「XX公司归属于上市公司股东的净利润是多少」
    改写由 LLM（config 的 CHAT_MODEL_NAME，即 qwen4-max）完成，Prompt 在 config。

配置开关（见 config/settings.py）：
    ENABLE_QUERY_REWRITE   False 时跳过改写，直接用原始问题检索。
    QUERY_REWRITE_TEMPERATURE  改写温度。
    （改写用 LLM 沿用 CHAT_MODEL_NAME，由 get_chat() 统一创建，无独立模型名配置。）

对外契约：
    QueryRewriter.rewrite(query) -> str
        成功返回改写后的问题；失败或未启用时返回原始 query（不阻断主流程）。
"""

from config import settings
from config.prompts import QUERY_REWRITE_PROMPT
from .llm import get_chat


class QueryRewriter:
    """query 改写门面：按 settings.ENABLE_QUERY_REWRITE 决定是否改写。"""

    def __init__(self):
        self._chat = None

    def _ensure_chat(self):
        if self._chat is None:
            self._chat = get_chat()
        return self._chat

    def rewrite(self, query: str) -> str:
        """改写 query；未启用或失败时原样返回（不阻断主流程）。"""
        if not settings.ENABLE_QUERY_REWRITE:
            return query
        user = QUERY_REWRITE_PROMPT.format(input=query)
        try:
            rewritten = self._ensure_chat().chat(
                system="",  # 改写只需一条 user 指令，Prompt 已含完整要求
                user=user,
                temperature=settings.QUERY_REWRITE_TEMPERATURE,
                timeout=settings.GENERATE_TIMEOUT,
            )
        except Exception:
            # 改写失败不阻断主流程：退化为用原始 query 检索。
            return query
        return rewritten if rewritten else query
