"""
解析模块（parser.py）—— 用 PyMuPDF 把财报 PDF 解析成结构化文本。

处理要点：
  1. 逐页抽取文本，同时识别每页的「块」（block）布局，用于判断是否多栏。
  2. 表格：PyMuPDF 的 page.find_tables() 能识别真正的表格（横排），
     但对财报里大量「竖排展开」的键值对/财务表，find_tables 常常失效。
     因此本模块的策略是：先用 find_tables 拿横排真表格，
     竖排表则靠下游 splitter 的「表格语义边界」识别（见 splitter.py）。
  3. 每一页都附带「页码 + 原始文件名」元数据，供后续追溯来源。

设计原则：解析只负责「把 PDF 变成带结构的文本流」，不删内容；
删内容（页眉页脚等）交给 cleaner，切分交给 splitter，职责单一。
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import pymupdf


@dataclass
class PageBlock:
    """一页 PDF 解析后的结构。"""
    page_no: int                  # 页码（从 1 开始）
    text: str                     # 该页全部文本（get_text 原始顺序）
    tables: List[dict] = field(default_factory=list)   # find_tables 识别出的横排真表格
    num_blocks: int = 0           # 布局块数，用于判断多栏
    num_columns_hint: int = 1     # 疑似栏数（启发式）


@dataclass
class ParsedDocument:
    """一篇财报 PDF 的解析结果。"""
    file_path: Path
    pages: List[PageBlock]
    metadata: dict

    @property
    def full_text(self) -> str:
        return "\n".join(p.text for p in self.pages)


def _extract_tables(page) -> List[dict]:
    """抽取横排真表格，转成 dict（表头 + 行）。失败时返回空。"""
    tables = []
    try:
        found = page.find_tables()
        for t in found.tables:
            header = t.header.names if t.header else None
            rows = t.extract()
            if not rows:
                continue
            tables.append({
                "header": header,
                "rows": rows,
                "bbox": list(t.bbox),
            })
    except Exception:
        # find_tables 在复杂版面可能抛异常，保守处理：放弃表格，不影响正文
        pass
    return tables


def _estimate_columns(page, text_blocks) -> int:
    """
    启发式估计该页是否多栏排版。
    依据：横向并列、且纵向重叠的文本块数量。
    财报正文大多是单栏，但「公司信息」「股票简况」等板块偶尔两栏。
    这里只给一个「疑似栏数」提示，不做强制多栏拆分，避免误拆正文。
    """
    if not text_blocks:
        return 1
    # 按块的中心 x 坐标聚类：若存在两个明显分离的 x 中心群，判定为两栏
    xs = sorted((b[0] + b[2]) / 2 for b in text_blocks if (b[2] - b[0]) > 0)
    if len(xs) < 4:
        return 1
    # 简单判定：中位数两侧各存在足够多的块，且间距明显
    mid = xs[len(xs) // 2]
    left = [x for x in xs if x < mid - 20]
    right = [x for x in xs if x > mid + 20]
    if len(left) >= 2 and len(right) >= 2:
        return 2
    return 1


def parse_pdf(file_path: str | Path, extract_tables: bool = True) -> ParsedDocument:
    """
    解析一篇财报 PDF。

    参数：
        extract_tables   是否调用 find_tables 识别横排表格。
                         注：当前分层切分器（splitter）走的是「竖排表格识别」，
                         尚未消费这里的横排表格结果；且 find_tables 极慢（单页 ~2s）。
                         加量批处理时传 False 跳过，可把解析耗时砍掉约 90%。

    返回 ParsedDocument，含逐页文本 + 表格 + 布局提示。
    """
    path = Path(file_path)
    doc = pymupdf.open(str(path))

    pages: List[PageBlock] = []
    for i, page in enumerate(doc):
        page_no = i + 1
        text = page.get_text()

        # 布局块（用于多栏判断）
        blocks = page.get_text("blocks")
        text_blocks = [b for b in blocks if b[6] == 0]  # type 0 = 文本块

        tables = _extract_tables(page) if extract_tables else []

        pages.append(PageBlock(
            page_no=page_no,
            text=text,
            tables=tables,
            num_blocks=len(text_blocks),
            num_columns_hint=_estimate_columns(page, text_blocks),
        ))

    metadata = {
        "file_name": path.name,
        "page_count": doc.page_count,
        "title": doc.metadata.get("title", ""),
        "creator": doc.metadata.get("creator", ""),
    }
    doc.close()
    return ParsedDocument(file_path=path, pages=pages, metadata=metadata)
