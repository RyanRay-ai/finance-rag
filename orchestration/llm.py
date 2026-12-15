"""
LLM 调用封装（llm.py）—— 编排层里 query 改写 + 答案生成共用的百炼调用。

设计原则：
    LLM 统一走阿里云百炼，API Key 从环境变量读（不硬编码），
    模型名从 config 读（不写死）。query 改写和答案生成只是「system/user 文案
    + 温度」不同，底层调用逻辑完全一致，所以收拢到这一个模块。

关键实现说明（阶段 4 踩坑，务必保留）：
    当前 DASHSCOPE_API_KEY 是「业务空间（workspace）接入点」的 key（sk-ws- 前缀）。
    实测这类 key 走 dashscope 原生 Generation 接口（/api/v1/services/aigc/text-generation）
    调 qwen4-max 会报「url error, please check url」（模型名路由失败），
    但走 OpenAI 兼容协议（/compatible-mode/v1/chat/completions）则完全可用。
    因此本模块改用 OpenAI 兼容协议 + 标准 HTTP 调用，零额外依赖（不引 openai 库），
    且对 config 里的模型名无感——CHAT_MODEL_NAME 是什么就用什么，不用改 config。
"""

import json
import os
import time
import urllib.request
from typing import Optional

from config import settings

# OpenAI 兼容协议端点（百炼官方文档：compatible-mode/v1）。
# 不走 dashscope 原生 Generation 端点，原因见上方 docstring。
_COMPAT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def _clear_loopback_proxy():
    """清掉指向本机回环地址的注入代理（沙箱/IDE 常见），避免请求走本地代理 502。

    只清理指向 127.0.0.1 / localhost 的代理，用户自己在系统里配的真实代理不受影响。
    （与 rerank/reranker.py 的 _ensure_hf_env 同思路。）
    """
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        val = os.environ.get(var)
        if val and ("127.0.0.1" in val or "localhost" in val):
            os.environ.pop(var, None)


class DashScopeChat:
    """阿里云百炼 LLM 调用封装（OpenAI 兼容协议，懒加载无状态）。"""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        self.model = model or settings.CHAT_MODEL_NAME
        self.api_key = api_key or settings.DASHSCOPE_API_KEY

    # ------------------------------------------------------------------
    # 内部：组装请求 messages
    # ------------------------------------------------------------------
    def _build_messages(self, system: str, user: str) -> list:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        return messages

    # ------------------------------------------------------------------
    # 内部：发一次请求，返回原始 HTTP 响应对象（流式/非流式共用）
    # ------------------------------------------------------------------
    def _request(self, payload: dict, timeout: int):
        _clear_loopback_proxy()
        data = json.dumps(payload).encode("utf-8")
        url = _COMPAT_BASE_URL + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"百炼 LLM 调用失败 HTTP {e.code}: {err_body[:300]}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"百炼 LLM 调用异常: {e}") from e

    def chat(self, system: str, user: str, temperature: float = 0.3,
             timeout: int = 60, return_usage: bool = False):
        """一次单轮对话，返回模型回复文本。

        参数：
            system       system 提示词（可为空字符串）
            user         user 提示词
            temperature  采样温度
            timeout      调用超时（秒）
            return_usage 若为 True，返回 (text, usage_dict) 元组，
                         usage_dict = {"prompt_tokens": int, "completion_tokens": int,
                                       "total_tokens": int}；否则只返回 text（向后兼容）。
        返回：模型回复文本（去除首尾空白），或 (text, usage) 元组。
        """
        messages = self._build_messages(system, user)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }

        with self._request(payload, timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        # OpenAI 兼容协议返回结构：choices[0].message.content
        try:
            text = body["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"百炼 LLM 返回结构异常: {body}") from e

        if return_usage:
            usage = body.get("usage") or {}
            usage_dict = {
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
            }
            return text, usage_dict
        return text

    def stream_chat(self, system: str, user: str, temperature: float = 0.3,
                    timeout: int = 60):
        """流式单轮对话（SSE），用于测「首字延迟」与逐段输出。

        参数同 chat()。

        返回：(text, first_token_sec, usage_dict)
            text            拼接后的完整回复文本
            first_token_sec 从发出请求到收到第一个 token 的耗时（秒）
            usage_dict      同 chat() 的 usage 结构（若无则各项为 0）
        """
        messages = self._build_messages(system, user)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        t0 = time.perf_counter()
        resp = self._request(payload, timeout)

        text_parts = []
        first_token_sec = None
        usage_dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        try:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # usage 可能单独出现在最后一个 chunk（stream_options.include_usage）
                if chunk.get("usage"):
                    u = chunk["usage"]
                    usage_dict = {
                        "prompt_tokens": u.get("prompt_tokens", 0),
                        "completion_tokens": u.get("completion_tokens", 0),
                        "total_tokens": u.get("total_tokens", 0),
                    }
                    continue

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if first_token_sec is None:
                        first_token_sec = time.perf_counter() - t0
                    text_parts.append(piece)
        finally:
            resp.close()

        return "".join(text_parts).strip(), first_token_sec, usage_dict

    def stream_chat_iter(self, system: str, user: str, temperature: float = 0.3,
                         timeout: int = 60):
        """真流式单轮对话生成器：边收 token 边 yield，供 /chat/stream 逐段推送。

        与 stream_chat() 的差异：
            stream_chat() 把所有 delta 攒进 text_parts，最后一次性 join 返回
            （底层 SSE 已逐 token 到达，只是没往外吐）。
            本方法则每收到一个 delta.content 就立刻 yield 出去，实现「真流式」。

        产出协议：
            每次 yield 一个 dict，字段：
                type    "delta"（文本增量）| "done"（结束，带 usage 与首字延迟）
                文本增量时另有 "text" 字段；done 时另有 "first_token_sec"、"usage"。
            首个 delta 前，生成器内部会先发一次带 first_token_sec 的元信息吗？
            不——为保持简单，first_token_sec 只在结束的 done 事件里一次性给出。
            调用方若要在流开始前就拿到首字延迟，可在收到第一个 delta 时自己计时。

        用法：
            for event in chat.stream_chat_iter(system, user):
                if event["type"] == "delta":
                    print(event["text"], end="", flush=True)
                else:  # done
                    print(event["usage"], event["first_token_sec"])
        """
        messages = self._build_messages(system, user)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        t0 = time.perf_counter()
        resp = self._request(payload, timeout)

        first_token_sec = None
        usage_dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        try:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                # usage 单独出现在最后一个 chunk（stream_options.include_usage）
                if chunk.get("usage"):
                    u = chunk["usage"]
                    usage_dict = {
                        "prompt_tokens": u.get("prompt_tokens", 0),
                        "completion_tokens": u.get("completion_tokens", 0),
                        "total_tokens": u.get("total_tokens", 0),
                    }
                    continue

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    if first_token_sec is None:
                        first_token_sec = time.perf_counter() - t0
                    yield {"type": "delta", "text": piece}
        finally:
            resp.close()

        # 结束事件：把首字延迟和 usage 一次性带出
        yield {
            "type": "done",
            "first_token_sec": first_token_sec,
            "usage": usage_dict,
        }


# 模块级单例：编排层多次调用（改写 + 生成）复用同一个 client。
_chat_singleton: Optional[DashScopeChat] = None


def get_chat() -> DashScopeChat:
    global _chat_singleton
    if _chat_singleton is None:
        _chat_singleton = DashScopeChat()
    return _chat_singleton
