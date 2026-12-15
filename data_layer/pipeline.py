"""
阶段 1 主流程（pipeline.py）—— 把「解析 → 清洗 → 分层切分 → 向量化入库」串起来。

用法（在 finance-rag/ 目录下，已激活项目环境）：

    # 1. 先「干跑」看切分效果（不调 embedding、不写库、不花钱）
    python -m data_layer.pipeline --sample-dir data/raw --dry-run

    # 2. 确认切分没问题后，再真正 embedding + 入库
    python -m data_layer.pipeline --sample-dir data/raw

语料规模建议：
    先用 5-10 篇样张跑通整条链路，确认切分质量后再加量。严禁一次全量。
"""

import argparse
import sys
from pathlib import Path

from .parser import parse_pdf
from .splitter import HierarchicalSplitter
from .vectorstore import DashScopeEmbedder, build_chroma_client, get_or_create_collection, upsert_chunks
from config import settings


def _list_pdfs(sample_dir: Path) -> list[Path]:
    """列出目录下所有 PDF（按文件名排序，稳定）。"""
    pdfs = sorted(sample_dir.glob("*.pdf"))
    return pdfs


def run_pipeline(sample_dir: str | Path, dry_run: bool = True, max_files: int | None = None):
    """跑通整条链路，返回统计信息。"""
    sample_dir = Path(sample_dir)
    pdfs = _list_pdfs(sample_dir)
    if max_files:
        pdfs = pdfs[:max_files]

    print(f"发现 {len(pdfs)} 篇 PDF 样张：")
    for p in pdfs:
        print(f"  - {p.name}")
    print()

    splitter = HierarchicalSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )

    # 汇总统计
    stats = {
        "files": 0,
        "pages": 0,
        "chunks": 0,
        "by_type": {"text": 0, "table": 0, "heading": 0},
        "multi_col_pages": 0,
    }

    all_chunks = []
    for pdf in pdfs:
        print(f"=== 解析 {pdf.name} ===")
        parsed = parse_pdf(pdf)
        stats["files"] += 1
        stats["pages"] += parsed.metadata["page_count"]

        # 统计多栏页
        for page in parsed.pages:
            if page.num_columns_hint > 1:
                stats["multi_col_pages"] += 1

        chunks = splitter.split_document(parsed)
        stats["chunks"] += len(chunks)
        for c in chunks:
            stats["by_type"][c.chunk_type] = stats["by_type"].get(c.chunk_type, 0) + 1
        all_chunks.extend(chunks)

        print(f"  页数={parsed.metadata['page_count']}, 切出 chunk={len(chunks)}")
        # dry-run 时打印每个 chunk 预览
        if dry_run:
            for c in chunks:
                head = c.text[:60].replace("\n", " / ")
                print(f"    [{c.chunk_type:7s}] p{c.page_start:>3d} | {c.heading_path[-1] if c.heading_path else '-':<12s} | {head}")
        print()

    print("=" * 60)
    print("汇总统计：")
    print(f"  文件数     : {stats['files']}")
    print(f"  总页数     : {stats['pages']}")
    print(f"  多栏页数   : {stats['multi_col_pages']}")
    print(f"  总 chunk 数: {stats['chunks']}")
    print(f"  类型分布   : {stats['by_type']}")
    print("=" * 60)

    # 入库（非 dry-run）
    if not dry_run and all_chunks:
        print("\n开始向量化入库 ...")
        client = build_chroma_client()
        collection = get_or_create_collection(client)
        embedder = DashScopeEmbedder()
        n = upsert_chunks(collection, all_chunks, embedder=embedder, dry_run=False)
        print(f"已写入 {n} 个 chunk 到 collection '{collection.name}'，路径 {settings.CHROMA_DIR}")

    return stats, all_chunks


def main():
    parser = argparse.ArgumentParser(description="阶段1：财报 PDF 解析→清洗→切分→入库")
    parser.add_argument("--sample-dir", type=str, default=str(settings.RAW_DOCS_DIR),
                        help="样张 PDF 目录（默认 config 里的 RAW_DOCS_DIR）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只跑解析+切分，不调 embedding、不写库（先看切分质量）")
    parser.add_argument("--max-files", type=int, default=None,
                        help="最多处理 N 篇（用于控制规模，铁律：先 5-10 篇）")
    args = parser.parse_args()

    run_pipeline(args.sample_dir, dry_run=args.dry_run, max_files=args.max_files)


if __name__ == "__main__":
    main()
