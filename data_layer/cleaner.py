"""
清洗模块（cleaner.py）—— 财报 PDF 文本清洗。

财报 PDF 的常见脏格式（本项目实测发现）：
  1. 页眉：每页开头固定出现「报告标题」+「页码 / 总页数」，例如「2022 年年度报告」「4 / 170」。
  2. 页脚：页码或空行。
  3. 目录页：带大量点号引导线（……）。
  4. 表格被 PDF 抽取成「竖排展开」：表头标签和数值一行一个竖着排，
     例如「营业收入 / 119,199,841.13 / 139,519,491.64 ...」，行列对应关系靠阅读顺序维持。
  5. 换行导致的断词/断行：中文行内硬换行把一句话拆成多行。
  6. 数字千分位逗号（34,373,694.03）、□/√ 勾选框、全角/半角混杂空格。

本模块只做「文本级」清洗，不负责切分（切分交给 splitter.py）。
设计原则：清洗要保守——宁可少删，不要误删正文。所有规则都基于已观测到的格式，
逐条可关闭，方便后续按新发现的格式问题追加。
"""

import re


# ---------------------------------------------------------------------------
# 页眉 / 页脚 正则（基于 600080 金花股份 年报实测）
# ---------------------------------------------------------------------------
# 页眉第一行常见形态：「2022 年年度报告」「2022 年年度报告摘要」「2023 年半年度报告」
# 「2023 年第三季度报告」「北京同仁堂股份有限公司  2023 年年度报告」等
# 报告类型枚举（含「第X季度报告」完整表述）
_REPORT_TYPE = (
    r"(?:"
    r"年度报告摘要|半年度报告摘要|年度报告|半年度报告|"
    r"第一季度报告|第二季度报告|第三季度报告|第四季度报告|"
    r"一季度报告|二季度报告|三季度报告|四季度报告"
    r")"
)
# 纯「年份 + 报告类型」行
_RE_YEAR_TITLE = re.compile(r"^\s*\d{4}\s*年" + _REPORT_TYPE + r"\s*$")
# 「公司名 + 年份 + 报告类型」行（公司名在行首，含中文/括号/空格，后跟年份）
_RE_COMPANY_TITLE = re.compile(r"^[\u4e00-\u9fff（）()·\s]*\d{4}\s*年" + _REPORT_TYPE + r"\s*$")

REPORT_TITLE_PATTERNS = [
    _RE_YEAR_TITLE,
    _RE_COMPANY_TITLE,
]

# 页码形态：「4 / 170」「4/170」「- 4 -」「第 4 页」
PAGE_NUM_PATTERNS = [
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),          # 4 / 170
    re.compile(r"^\s*[-—–]?\s*\d+\s*[-—–]?\s*$"),  # - 4 -
    re.compile(r"^\s*第\s*\d+\s*页\s*$"),
]

# 目录引导线整行（大量点号 + 页码）
TOC_LINE_PATTERN = re.compile(r"^\s*\.{4,}\s*\d*\s*$")


def _is_header_line(line: str) -> bool:
    """判断单行是否为页眉（报告标题）或页码。"""
    s = line.strip()
    if not s:
        return False
    for pat in REPORT_TITLE_PATTERNS:
        if pat.match(s):
            return True
    for pat in PAGE_NUM_PATTERNS:
        if pat.match(s):
            return True
    return False


def _is_toc_line(line: str) -> bool:
    """判断单行是否为目录页的引导线行。"""
    return bool(TOC_LINE_PATTERN.match(line.strip()))


def clean_text(text: str,
               remove_headers: bool = True,
               remove_page_numbers: bool = True,
               remove_toc_guides: bool = True,
               normalize_whitespace: bool = True) -> str:
    """
    清洗一页（或整篇）财报文本。

    参数：
        text                    原始文本（通常是一页 get_text() 的结果）
        remove_headers          是否删除页眉（报告标题行）
        remove_page_numbers     是否删除独立页码行
        remove_toc_guides       是否删除目录引导线行
        normalize_whitespace    是否规整空白（多空格→单空格、去行首尾空白）

    返回：清洗后的文本。
    """
    lines = text.split("\n")
    kept = []
    for line in lines:
        s = line.strip()
        if not s:
            # 空行：保留一个换行作为段落边界信号（连续空行压成一个）
            if kept and kept[-1] != "":
                kept.append("")
            continue

        # 目录引导线（几乎无信息量，且会干扰切分）
        if remove_toc_guides and _is_toc_line(s):
            continue

        # 页眉 / 页码
        if remove_headers and _is_header_line(s):
            continue

        if remove_page_numbers and _is_header_line(s):
            continue

        # 规整行内空白：把多个连续空白压成一个空格（保留中英文之间的自然间隔）
        if normalize_whitespace:
            s = re.sub(r"[ \t\u3000]+", " ", s)
            s = s.strip()

        kept.append(s)

    # 去掉结尾多余空行
    while kept and kept[-1] == "":
        kept.pop()

    return "\n".join(kept)


def clean_page_text(text: str) -> str:
    """清洗单页文本（默认全开）。"""
    return clean_text(text)


def detect_page_header(page_text: str) -> str | None:
    """返回页眉文本（若存在），用于排查。返回 None 表示未识别到页眉。"""
    lines = page_text.split("\n")
    for line in lines[:5]:
        s = line.strip()
        if not s:
            continue
        for pat in REPORT_TITLE_PATTERNS:
            if pat.match(s):
                return s
    return None
