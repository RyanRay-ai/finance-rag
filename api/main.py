"""接入层（Application Layer）—— 阶段 5：FastAPI 封装 /ingest /chat。

启动方式（在 finance-rag/ 目录下，已激活项目环境）：

    conda run -n finance-rag uvicorn api.main:app --host 127.0.0.1 --port 8000

启动后可访问：
    http://127.0.0.1:8000/docs   —— Swagger 交互式文档（可在线调试接口）

接口：
    POST /ingest   文档入库（接收 PDF 路径 或 文本）
    POST /chat     问答（完整编排流程：改写→召回→RRF→重排→生成，返回答案+引用）

说明：
    * 检索/重排/LLM 组件在进程内懒加载并复用，避免每次请求重复加载模型。
    * 流式输出（SSE）已实现：POST /chat/stream 复用 answer_stream()，
      逐 token 以标准 SSE 格式推送（见该接口 docstring）。
"""

import hashlib
import json
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import settings
from data_layer.parser import parse_pdf
from data_layer.splitter import HierarchicalSplitter
from data_layer.vectorstore import (
    DashScopeEmbedder, build_chroma_client, get_or_create_collection, upsert_chunks,
)
from orchestration.pipeline import RagPipeline


app = FastAPI(
    title="财报领域知识库问答系统",
    description="上市公司财报 RAG 系统：文档入库 + 智能问答（含引用来源）。",
    version="0.1.0",
)

# 进程级单例：检索 + 重排模型重，懒加载后复用。
_pipeline: Optional[RagPipeline] = None


def _get_pipeline() -> RagPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RagPipeline()
    return _pipeline


# ---------------------------------------------------------------------------
# 安全与健壮性常量（阶段 0 后补的安全修复，不散落到各层）
# ---------------------------------------------------------------------------
# /ingest 上传文件大小上限（字节）。财报 PDF 单篇通常几 MB，20MB 足够，
# 同时挡住恶意超大上传把服务器磁盘/内存打爆。
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

# 允许上传的扩展名（小写比较）
ALLOWED_EXTENSIONS = {".pdf"}

# PDF 文件头魔数：合法 PDF 必须以 "%PDF-" 开头。校验它防止「改个 .pdf 后缀
# 的 txt/exe 文件」混进来。
PDF_MAGIC = b"%PDF-"


# ---------------------------------------------------------------------------
# 依赖异常 → HTTP 状态码映射（统一把内部异常变成清晰的 502/503）
# ---------------------------------------------------------------------------
# 502 Bad Gateway：上游服务（百炼 LLM/Embedding、在线 rerank）不可用或返回错误。
# 503 Service Unavailable：本地依赖（Chroma 存储）暂不可用。
_UPSTREAM_EXCEPTIONS = (
    # 百炼 / DashScope 相关
    RuntimeError,
    TimeoutError,
    ConnectionError,
)

# 子路径：百炼相关异常里，凡是 "dashscope" / "embedding" / "llm" 相关 → 502。
def _classify_exception(exc: Exception) -> int:
    """把一个内部异常映射成 HTTP 状态码。"""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()

    # 明确的上游调用（百炼）异常 → 502
    if any(k in name for k in ("dashscope", "embedding", "textembedding")):
        return 502
    if any(k in msg for k in ("dashscope", "embedding", "url error", "invalidapikey", "unauthorized")):
        return 502
    # LLM / 生成层异常 → 502
    if any(k in name for k in ("llm", "chat", "generation", "openai", "httperror", "urlerror")):
        return 502
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return 502

    # Chroma / 存储层异常 → 503
    if any(k in name for k in ("chroma", "sqlite", "hnsw", "storage", "index")):
        return 503

    # 解析 / 其他 → 502（数据解析失败视为上游处理失败）
    return 502


def _as_http_error(exc: Exception, context: str) -> HTTPException:
    """把内部异常包装成带清晰信息的 HTTPException，状态码按依赖类型映射。"""
    status = _classify_exception(exc)
    return HTTPException(
        status_code=status,
        detail=f"{context}失败：{type(exc).__name__}: {exc}",
    )


# ---------------------------------------------------------------------------
# 请求体模型
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    query: str = Field(..., description="用户提问（支持口语化）")


# ---------------------------------------------------------------------------
# POST /ingest（安全版：只收上传文件，不收服务端路径）
# ---------------------------------------------------------------------------
@app.post("/ingest")
def ingest(file: UploadFile):
    """文档入库：接收上传的 PDF 文件，写盘后走数据层（解析→清洗→切分→向量化）。

    安全设计（替换旧的 pdf_path 方案）：
        * 只接收 multipart 上传的文件，不再接受服务端任意路径，杜绝
          「传一个 /etc/xxx.pdf 就能读服务器任意文件」的路径遍历漏洞。
        * 落盘到固定目录 data/raw/，文件名用 uuid 重命名，杜绝路径穿越。
        * 三重校验：扩展名必须是 .pdf、大小上限、文件头魔数 %PDF。
    """
    original_name = file.filename or ""

    # 校验 1：扩展名
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型 '{ext}'，仅支持 {sorted(ALLOWED_EXTENSIONS)}",
        )

    # 校验 2：文件头魔数（读前 8 字节判断是否真 PDF，防止伪装后缀）
    header = file.file.read(8)
    file.file.seek(0)  # 重置游标，供后续读全量
    if not header.startswith(PDF_MAGIC):
        raise HTTPException(status_code=400, detail="文件不是合法的 PDF（文件头非 %PDF）")

    # 校验 3：大小上限（读全量时顺带统计字节数）
    raw_dir = Path(settings.RAW_DOCS_DIR)
    raw_dir.mkdir(parents=True, exist_ok=True)
    # 用 uuid 重命名，不信任客户端传来的文件名，杜绝路径穿越
    safe_name = f"{uuid.uuid4().hex}.pdf"
    dest = raw_dir / safe_name

    total = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = file.file.read(1024 * 1024)  # 1MB 一块
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    out.close()
                    dest.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件超过大小上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
                    )
                out.write(chunk)
    finally:
        file.file.close()

    if total == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="上传的文件为空")

    # 解析 + 切分（内部异常统一映射为 502/503，不再裸抛 500）
    try:
        parsed = parse_pdf(dest)
        splitter = HierarchicalSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        chunks = splitter.split_document(parsed)
    except Exception as exc:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        raise _as_http_error(exc, "解析/切分") from exc

    # 向量化入库（embedding 失败 → 502，Chroma 失败 → 503）
    try:
        client = build_chroma_client()
        collection = get_or_create_collection(client)
        embedder = DashScopeEmbedder()
        n = upsert_chunks(collection, chunks, embedder=embedder, dry_run=False)
    except Exception as exc:  # noqa: BLE001
        raise _as_http_error(exc, "入库") from exc

    # 入库成功后重建进程内单例的 BM25 索引，让新增文档立刻被关键词路搜到，
    # 无需重启服务（向量库已写入，但内存 BM25 索引不会自动跟新）。
    try:
        _get_pipeline()._ensure_retriever().rebuild_bm25()
    except Exception as exc:  # noqa: BLE001
        raise _as_http_error(exc, "重建 BM25 索引") from exc

    return {
        "status": "ok",
        "filename": original_name,
        "saved_as": safe_name,
        "ingested_chunks": n,
        "collection": collection.name,
    }


# ---------------------------------------------------------------------------
# POST /chat
# ---------------------------------------------------------------------------
@app.post("/chat")
def chat(req: ChatRequest):
    """问答：走完整编排流程（改写→召回→RRF→重排→生成），返回答案 + 引用来源。"""
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")
    try:
        result = _get_pipeline().answer(req.query.strip())
    except Exception as exc:  # noqa: BLE001
        raise _as_http_error(exc, "问答") from exc
    return {
        "query": req.query,
        "rewritten_query": result["rewritten_query"],
        "answer": result["answer"],
        "sources": result["sources"],
    }


# ---------------------------------------------------------------------------
# POST /chat/stream（SSE 真流式）
# ---------------------------------------------------------------------------
@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """流式问答：复用 answer_stream()，逐 token 以 SSE 推给客户端。

    标准 SSE 格式：
        每个文本增量   data: {"type":"delta","text":"..."}\n\n
        结束事件       data: {"type":"done","first_token_sec":...,"usage":...,"sources":...,"rewritten_query":...}\n\n
        流结束         data: [DONE]\n\n
    """
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")

    def event_stream():
        try:
            for event in _get_pipeline().answer_stream(req.query.strip()):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:  # noqa: BLE001
            err = _classify_exception(exc)
            yield (
                f"data: {json.dumps({'type': 'error', 'detail': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False)}\n\n"
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            # 禁用客户端/中间层缓存，确保每个 delta 实时推送。
            "Cache-Control": "no-cache",
            # 关闭 Nginx 等反代的响应缓冲，否则 SSE 会被攒成整块再下发，失去流式效果。
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# GET /health（真检查依赖，不再永远 OK）
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """健康检查：真的探测关键依赖（Chroma 是否可读 + collection 是否就位），
    而非无脑返回 ok。任一项不通过返回 503，便于负载均衡/监控判断真实可用性。"""
    checks = {}

    # 1. Chroma 存储是否可读（能列出 collection）
    try:
        client = build_chroma_client()
        names = [c.name for c in client.list_collections()]
        checks["chroma"] = "ok"
        checks["collections"] = names
    except Exception as exc:  # noqa: BLE001
        checks["chroma"] = f"error: {type(exc).__name__}: {exc}"

    # 2. 目标 collection 是否已创建（有数据才算是「就绪」）
    try:
        coll = get_or_create_collection(client)
        cnt = coll.count()
        checks["collection"] = coll.name
        checks["document_count"] = cnt
    except Exception as exc:  # noqa: BLE001
        checks["collection"] = f"error: {type(exc).__name__}: {exc}"
        checks["document_count"] = -1

    # 3. API Key 是否已配置（缺失时问答/入库会 502，提前暴露）
    checks["dashscope_api_key_configured"] = bool(settings.DASHSCOPE_API_KEY)

    # 依赖任一异常 → 503；否则 200
    degraded = (
        checks.get("chroma", "").startswith("error")
        or checks.get("collection", "").startswith("error")
    )
    if degraded:
        return JSONResponse(status_code=503, content={"status": "degraded", "checks": checks})
    return {"status": "ok", "checks": checks}
