"""
向量化入库模块（vectorstore.py）—— 把切分好的 Chunk 写入 Chroma。

技术选型：
    Embedding  -> 阿里云百炼 text-embedding-v4（DashScope）
    向量库     -> Chroma（本地持久化）

职责：
    1. 封装 DashScope embedding 调用（批量，带失败重试与降级）。
    2. 封装 Chroma collection 的创建 / 写入。
    3. 每个 chunk 携带元数据：来源文件、页码、标题路径、chunk 类型。

注意：
    text-embedding-v4 在线调用有成本与限流。阶段 1 铁律「先跑通再规模化」，
    所以本模块默认单批处理，且提供 dry_run 开关（不真正调 API，只打印将入库内容），
    用于先验证切分质量再花钱 embedding。
"""

import time
from typing import List

from config import settings


# ---------------------------------------------------------------------------
# Embedding 封装
# ---------------------------------------------------------------------------
class DashScopeEmbedder:
    """阿里云百炼 text-embedding-v4 封装。"""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or settings.DASHSCOPE_API_KEY
        self.model = model or settings.EMBEDDING_MODEL_NAME
        self._client = None

    def _ensure_client(self):
        if self._client is None:
            import dashscope
            dashscope.api_key = self.api_key
            from dashscope import TextEmbedding
            self._client = TextEmbedding
        return self._client

    def embed(self, texts: List[str]) -> List[List[float]]:
        """批量 embedding，返回与 texts 等长的向量列表。

        超时与重试：单批调用带 timeout（settings.EMBEDDING_TIMEOUT），
        失败（抛异常或 status_code != 200）按指数退避重试，退避时长
        `0.5 * (2 ** n)` 秒，重试 settings.EMBEDDING_MAX_RETRY 次后仍失败则抛 RuntimeError。
        """
        client = self._ensure_client()
        vectors = []
        # text-embedding-v4 单批上限 10 条（实测超过会报 InvalidParameter）
        batch_size = 10
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            # 带超时 + 指数退避重试的单批调用
            resp = None
            last_err = None
            for attempt in range(settings.EMBEDDING_MAX_RETRY):
                try:
                    resp = client.call(
                        model=self.model,
                        input=batch,
                        timeout=settings.EMBEDDING_TIMEOUT,
                    )
                    if resp.status_code != 200:
                        last_err = RuntimeError(
                            f"embedding 失败 status={resp.status_code} msg={resp.message}"
                        )
                        resp = None
                    else:
                        break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    resp = None
                # 退避：第 n 次（0-based）失败 sleep 0.5 * (2 ** n) 秒
                time.sleep(0.5 * (2 ** attempt))
            if resp is None:
                raise RuntimeError(
                    f"embedding 重试 {settings.EMBEDDING_MAX_RETRY} 次后仍失败: {last_err}"
                )

            # v4 返回 resp.output['embeddings']，每条含 'embedding' 字段
            for item in resp.output["embeddings"]:
                vectors.append(item["embedding"])
            time.sleep(0.3)  # 轻微限流保护
        return vectors


# ---------------------------------------------------------------------------
# 入库封装
# ---------------------------------------------------------------------------
def build_chroma_client():
    """创建 / 打开本地 Chroma 客户端。"""
    import chromadb
    return chromadb.PersistentClient(path=str(settings.CHROMA_DIR))


def get_or_create_collection(client, name: str | None = None):
    name = name or settings.COLLECTION_NAME
    # 关键 1：禁用 Chroma 默认 embedding 函数。
    # 本项目 embedding 统一走 DashScope（在 upsert 时显式传入 embeddings），
    # 若不设 embedding_function=None，Chroma 会在首次写入时自动下载
    # 默认本地模型 all-MiniLM-L6-v2（79MB，从 HuggingFace 下载极慢），
    # 导致入库卡死数小时。
    #
    # 关键 2：调大 hnsw:sync_threshold，让 Chroma 的异步 compactor 永不触发。
    # chromadb 1.5.9 在 Windows 上有个已知 bug（issue #7090/#1589/#357）：
    # 累计写入量 ≥ sync_threshold（默认 1000）时，compactor 会自动合并 HNSW
    # 索引，写 data_level0.bin 时发生 torn write，索引永久损坏（报
    # "Error loading hnsw index"），且不可恢复。把 sync_threshold 设得比
    # 总数据量大，compactor 就不运行，索引不会损坏。
    # 参考：finance-rag/阶段1修复记录-Chroma索引.md
    return client.get_or_create_collection(
        name=name,
        embedding_function=None,
        metadata={
            "hnsw:space": "cosine",
            "hnsw:sync_threshold": 1000000,
            "hnsw:batch_size": 1000000,
        },
    )


def chunk_to_record(chunk) -> dict:
    """把 Chunk 转成 Chroma 需要的 (id, document, metadata) 记录。

    document（检索文本）会带上标题路径前缀：把「第X节 > 一、 > (一) > 1、」
    拼在正文前面，让标题层级真正进入 embedding 输入和 BM25 文本，
    使「分层切分」名副其实（检索时能靠标题层级定位章节），而不是只把
    heading_path 塞进 metadata 做展示用。

    长度语义（边界约定）：
        chunk_size 在切分器里只约束「正文」（chunk.text），标题路径前缀是
        检索时额外附加的定位信息，不计入 chunk_size。因此「前缀 + 正文」的
        总长可能超过 chunk_size（正文 1000 + 前缀 34 = 1034），这是有意为之，
        前缀带来的章节定位收益大于多出的几十个字符，故不在此做截断。
    """
    import hashlib
    heading_prefix = " > ".join(chunk.heading_path) if chunk.heading_path else ""
    # 检索文本 = 标题前缀 + 正文（标题路径非空时才拼，避免无标题 chunk 多出空行）
    if heading_prefix:
        doc = heading_prefix + "\n" + chunk.text
    else:
        doc = chunk.text

    # 稳定 id：文件名 + 页码 + 检索文本 hash，保证重跑幂等
    raw = f"{chunk.file_name}:{chunk.page_start}:{doc}"
    cid = hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]

    metadata = {
        "file_name": chunk.file_name,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "chunk_type": chunk.chunk_type,
        "heading_path": heading_prefix,
    }
    return cid, doc, metadata


def upsert_chunks(collection, chunks: List, embedder: DashScopeEmbedder | None = None,
                  dry_run: bool = False) -> int:
    """
    把 chunks 写入 collection。

    参数：
        dry_run    True 时只打印不真正 embedding / 写入（用于先验证切分质量）。
    返回：实际写入的 chunk 数。
    """
    if dry_run:
        print(f"[dry_run] 将入库 {len(chunks)} 个 chunk：")
        for c in chunks:
            print(f"  - [{c.chunk_type}] p{c.page_start} {c.text[:50]}...")
        return 0

    if embedder is None:
        embedder = DashScopeEmbedder()

    # 去重：财报里大量重复单元格（如「无」「√不适用」），相同文本只入库一份，
    # 避免重复 ID 报错，也避免检索时返回一堆重复结果。
    # 保留「文件+页码」信息到 metadata，便于追溯首次出现位置。
    ids, docs, metas = [], [], []
    seen_text = {}
    for c in chunks:
        cid, doc, meta = chunk_to_record(c)
        if doc in seen_text:
            continue
        seen_text[doc] = True
        ids.append(cid)
        docs.append(doc)
        metas.append(meta)

    if not docs:
        print("没有可入库的 chunk（全部重复）")
        return 0

    vectors = embedder.embed(docs)

    collection.upsert(
        ids=ids,
        documents=docs,
        metadatas=metas,
        embeddings=vectors,
    )
    return len(ids)
