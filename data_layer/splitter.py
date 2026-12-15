"""
分层切分模块（splitter.py）—— 财报文本的分层切分器。

改造自 LangChain 的 RecursiveCharacterTextSplitter，核心差异：
  1. 【表格优先】先识别「竖排表格」连续区（连续的数字行/单位行），
     表格区整体保留、绝不拆散，也绝不被误判为标题。
  2. 【标题层级】在非表格区识别财报章节标题（第X节 / 一、 / (一) / 数字序号），
     优先在标题边界切，保证一个 chunk 不跨章节。
  3. 【语义边界】标题边界之外，按段落（空行）切，超长段按句子切，
     最后才退回字符硬切（保留 overlap）。

财报标题层级（观测自 600080 金花股份 年报）：
  L1  第X节（第一节/第二节/...）                    —— 章
  L2  一、二、三、...（中文数字+顿号+中文内容）       —— 节
  L3  (一)(二)(三) ...（全角括号中文数字）           —— 小节
  L4  1、2、3、... / （1）（2）...（序号后必须跟中文）—— 条

关键修正（阶段 1 实测踩坑）：
  * 「5.57 / 8.49 / 19.63」这类纯数字行是表格单元格，绝不能当标题。
    因此 L4 标题要求序号后紧跟中文，纯数字/小数点行一律不算标题。
  * 标题行本身独立成一个 heading chunk，只出现一次（不再重复）。
"""

from dataclasses import dataclass, field
import re
from typing import List, Optional


# ---------------------------------------------------------------------------
# 标题层级正则
# ---------------------------------------------------------------------------
# L1 章：第X节 / 第X章（后面可跟标题文字，或独立成行如「第一节」）
_RE_L1 = re.compile(r"^\s*第[一二三四五六七八九十百]+[章节]")
# L2 节：一、二、...（中文数字 + 顿号 + 中文内容，内容须以中文开头）
_RE_L2 = re.compile(r"^\s*[一二三四五六七八九十]+、[\u4e00-\u9fff]")
# L3 小节：(一)(二) ...（全角括号中文数字 + 中文内容）
_RE_L3 = re.compile(r"^\s*[（(][一二三四五六七八九十]+[）)][\u4e00-\u9fff]")
# L4 条：1、2、... / （1）（2）...（序号后必须跟中文，排除 5.57 这类纯数字）
_RE_L4 = re.compile(r"^\s*(?:\d{1,2}、|（\d{1,2}）|\(\d{1,2}\))[\u4e00-\u9fff]")


def detect_heading_level(line: str) -> int:
    """识别一行是否为标题，返回层级（1-4），非标题返回 0。"""
    s = line.strip()
    if not s:
        return 0
    # 顺序：先判 L1，再 L2、L3、L4
    if _RE_L1.match(s):
        return 1
    if _RE_L2.match(s):
        return 2
    if _RE_L3.match(s):
        return 3
    if _RE_L4.match(s):
        return 4
    return 0


# ---------------------------------------------------------------------------
# 表格语义边界识别
# ---------------------------------------------------------------------------
# 财务数字：千分位逗号、小数点、% 、负数、单位（元/万元/亿元/股/人民币）。
# 注意：一行可能含多个数字（空格分隔），如「15,622.41 57,937.45」（四季度+合并），
# 所以要支持「数字(空格数字)*」的形态。
_RE_NUM = re.compile(
    r"^\s*[-+]?\d[\d,]*(?:\.\d+)?\s*(?:%|％|元|万元|亿元|股|人民币)?" 
    r"(?:\s+[-+]?\d[\d,]*(?:\.\d+)?\s*(?:%|％|元|万元|亿元|股|人民币)?)*\s*$"
)
# 单位说明行：单位：元 / 币种：人民币
_RE_UNIT = re.compile(r"单位[:：]")

# 表格里的「行标签」：短中文标签（如「营业收入」「归属于上市公司股东的净利润」），
# 无句末标点、不是标题、不是数字。
_RE_PURE_CHINESE = re.compile(r"^[\u4e00-\u9fff（）()：:、\s·\-]+$")


def _is_number_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and bool(_RE_NUM.match(s))


def _is_unit_line(line: str) -> bool:
    return bool(_RE_UNIT.search(line))


def _is_label_line(line: str) -> bool:
    """表格行标签：短中文行，无句末标点（不排除标题，标题型标签也纳入）。"""
    s = line.strip()
    if not s:
        return False
    # 纯中文（含数字被排除），且 ≤ 24 字，且不含句末标点
    if len(s) <= 24 and _RE_PURE_CHINESE.match(s) and not re.search(r"[。；！？；]", s):
        return True
    return False


def _is_table_cell(line: str) -> bool:
    """一行是否属于「竖排表格」的单元格（数字/单位/短标签）。"""
    return _is_number_line(line) or _is_unit_line(line) or _is_label_line(line)


def _is_heading_label(line: str) -> bool:
    """判断一行是否为「标题型的表格行标签」。

    财报竖排表格里，行标签常写成标题形式，如：
      「一、营业收入」「二、归属于母公司净利润」「（1）信用减值损失」「1、投资收益」
    这些既是标题、又是表格的行标签。判定条件：是 L2/L3/L4 标题，且内容短（≤24 字，
    不含句末标点），后面会紧跟数字行。
    """
    s = line.strip()
    if not s:
        return False
    level = detect_heading_level(s)
    if level not in (2, 3, 4):
        return False
    # 短标题、无句末标点，才可能是表格行标签
    if len(s) <= 24 and not re.search(r"[。；！？；]", s):
        return True
    return False


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    """一个切分块。"""
    text: str
    file_name: str
    page_start: int
    page_end: int
    heading_path: List[str] = field(default_factory=list)   # 所属标题路径
    chunk_type: str = "text"     # text | table | heading


# ---------------------------------------------------------------------------
# 分层切分器
# ---------------------------------------------------------------------------
class HierarchicalSplitter:
    """
    财报分层切分器。

    切分策略（按优先级）：
      0. 逐页清洗（去页眉页脚）。
      1. 每页内先识别「竖排表格」连续区，整体保留为 table chunk。
      2. 非表格区识别标题，标题独立成 heading chunk，并维护标题路径。
      3. 标题下属正文按段落切，超长段按句子切。
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100,
                 max_table_lines: int = 80, max_table_chars: int | None = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_table_lines = max_table_lines
        # 表格字符上限：默认取 chunk_size（与正文一致），避免超长表格 chunk。
        # 竖排表格按「标签行」切，标签与其后的数字绝不拆散。
        self.max_table_chars = max_table_chars if max_table_chars is not None else chunk_size

    # ---------------- 主入口 ----------------
    def split_document(self, parsed_doc) -> List[Chunk]:
        """对一篇 ParsedDocument 做分层切分。"""
        from .cleaner import clean_page_text

        chunks: List[Chunk] = []
        heading_stack: List[tuple] = []   # [(level, heading), ...]

        for page in parsed_doc.pages:
            cleaned = clean_page_text(page.text)
            if not cleaned.strip():
                continue
            chunks.extend(self._split_page(
                cleaned,
                file_name=parsed_doc.metadata["file_name"],
                page_no=page.page_no,
                heading_stack=heading_stack,
            ))
        return chunks

    # ---------------- 单页切分 ----------------
    def _split_page(self, text: str, file_name: str, page_no: int,
                    heading_stack: List[tuple]) -> List[Chunk]:
        """切分单页：先标表格区（含行标签），再切标题+正文。"""
        lines = text.split("\n")
        n = len(lines)

        # 1. 标记表格区。表格区 = 一段「标签行(含标题型) + 连续数字行」的竖排结构。
        #    关键：行标签和其后的数字必须同属一个表格区，才能合并进同一个 chunk。
        is_table = [False] * n
        i = 0
        while i < n:
            # 表格区起点：数字行，或「标题型标签行且后面紧跟数字行」
            start_here = _is_number_line(lines[i])
            if _is_heading_label(lines[i]):
                # 标题型标签：只有当其后紧跟数字行，才算表格行标签
                k = i + 1
                while k < n and not lines[k].strip():
                    k += 1
                start_here = k < n and _is_number_line(lines[k])
            if start_here:
                j = i
                num_count = 0
                # 向后扩展：数字行 / 单位行 / 标签行(含标题型) 都属于表格区
                while j < n:
                    if _is_number_line(lines[j]):
                        num_count += 1
                        j += 1
                    elif _is_unit_line(lines[j]) or _is_label_line(lines[j]) or _is_heading_label(lines[j]):
                        j += 1
                    elif not lines[j].strip():
                        # 空行：表格内部的空行也保留，但若空行后不再是数字/标签则停
                        j += 1
                    else:
                        break
                if num_count >= 2:
                    for k in range(i, j):
                        is_table[k] = True
                    i = j
                    continue
            i += 1

        # 2. 按表格区 / 非表格区分别处理
        chunks: List[Chunk] = []
        i = 0
        while i < n:
            if is_table[i]:
                j = i
                while j < n and is_table[j]:
                    j += 1
                table_text = "\n".join(lines[i:j]).strip()
                chunks.extend(self._split_table(table_text, file_name, page_no, heading_stack))
                i = j
            else:
                j = i
                while j < n and not is_table[j]:
                    j += 1
                text_part = "\n".join(lines[i:j]).strip()
                if text_part:
                    chunks.extend(self._split_text_part(text_part, file_name, page_no, heading_stack))
                i = j

        return chunks

    # ---------------- 表格切分 ----------------
    def _split_table(self, table_text: str, file_name: str, page_no: int,
                     heading_stack: List[tuple]) -> List[Chunk]:
        """竖排表格切分：按「标签 + 其后的数字」单元切，行数与字符数双上限。

        关键约束：标签行和它后面的数字必须留在同一个 chunk（这是检索
        「营业收入是多少」能同时命中标签+数字的前提），所以切分点只能落在
        标签行之前，绝不落在标签和数字之间。
        """
        heading_path = [h for _, h in heading_stack]
        lines = table_text.split("\n")

        # 1. 先按「标签边界」拆成原子单元：每个单元 = 标签行 + 其后连续的数字行。
        #    数字行不是切分点（它是标签的「值」）；标签行是下一个单元的开头。
        units: List[List[str]] = []   # 每个单元是一串行（标签 + 数字）
        cur: List[str] = []
        for line in lines:
            s = line.strip()
            if not s:
                if cur:
                    units.append(cur)
                    cur = []
                continue
            if cur and _is_number_line(line):
                # 数字行归属当前单元（跟在标签后）
                cur.append(line)
            elif _is_number_line(line):
                # 孤立的数字行（前面没有标签，如表格开头的数字），也归一个新单元
                cur.append(line)
            else:
                # 非数字行（标签/章节标题/单位）：开启新单元
                if cur:
                    units.append(cur)
                cur = [line]
        if cur:
            units.append(cur)

        # 2. 按行数 + 字符数双上限，把单元累积成 chunk。
        #    单个单元本身超限时（如一个「标签 + 超长数字」单元），走二次硬切
        #    （见 _hard_split_table_unit），但绝不拆散「标签 + 紧跟的第一个数字」。
        chunks: List[Chunk] = []
        buf_lines: List[str] = []
        buf_chars = 0
        for unit in units:
            unit_text = "\n".join(unit)
            unit_chars = len(unit_text)
            would_lines = len(buf_lines) + len(unit)
            would_chars = buf_chars + unit_chars + (1 if buf_lines else 0)
            # 超过任一上限且 buf 非空 → 先落盘当前 buf
            if buf_lines and (would_lines > self.max_table_lines or would_chars > self.max_table_chars):
                chunks.append(Chunk(
                    text="\n".join(buf_lines).strip(), file_name=file_name,
                    page_start=page_no, page_end=page_no,
                    heading_path=heading_path, chunk_type="table",
                ))
                buf_lines = []
                buf_chars = 0
            # 单个单元自身超限（超过 max_table_chars 或 max_table_lines）→ 二次硬切。
            # 此时 buf 必为空（前面已把超限 buf 落盘），二次切出的片段直接各成一个 chunk。
            if unit_chars > self.max_table_chars or len(unit) > self.max_table_lines:
                chunks.extend(self._hard_split_table_unit(
                    unit, file_name, page_no, heading_path,
                ))
                continue
            buf_lines.extend(unit)
            buf_chars = len("\n".join(buf_lines))

        if buf_lines:
            chunks.append(Chunk(
                text="\n".join(buf_lines).strip(), file_name=file_name,
                page_start=page_no, page_end=page_no,
                heading_path=heading_path, chunk_type="table",
            ))
        return chunks

    def _hard_split_table_unit(self, unit: List[str], file_name: str, page_no: int,
                               heading_path: List[str]) -> List[Chunk]:
        """二次硬切一个超限的表格单元（单标签 + 超长数字行）。

        边界修复：单个单元（如「标签 + 208 字符数字」）自身超过上限时，
        之前会原样输出成超长 chunk。这里对数字行做二次硬切，并把单位/年份
        表头（unit 内除标签与数字外的说明行）带到每个续块。

        关键红线：标签和它紧跟的第一个数字绝不拆散（这是会话2 修好的
        检索前提——拆散后「营业收入是多少」只能命中标签、漏掉数字）。
        所以标签 + 第一段数字先作为一个整体落盘，后续超长数字段再独立成块，
        每个续块带上标签（+ 表头）作为上下文。
        """
        chunks: List[Chunk] = []

        def _emit(text: str):
            if text.strip():
                chunks.append(Chunk(
                    text=text.strip(), file_name=file_name,
                    page_start=page_no, page_end=page_no,
                    heading_path=heading_path, chunk_type="table",
                ))

        # 标签 = 单元里第一个非数字行（通常唯一）；表头 = 其余非数字行
        # （单位/年份等说明行，可能出现在数字之间，作为续块上下文一并携带）。
        label = ""
        header_lines: List[str] = []
        number_lines: List[str] = []
        for line in unit:
            if _is_number_line(line):
                number_lines.append(line)
            elif not label:
                label = line
            else:
                header_lines.append(line)

        # 续块前缀：标签 + 表头。标签永在（保证「标签+数字」检索前提），
        # 表头若存在也带上。前缀本身很小（标签 ≤24 字），占用的预算可忽略。
        header = "\n".join([label] + header_lines)
        hdr = header + "\n" if header else ""
        budget = max(1, self.max_table_chars - len(hdr))

        # 【方案 A】单个「标签 + 数字」单元超过上限且无法无损切分时，明确报错，
        # 不静默拆坏财务数字。数字被硬切成两段后每段都是错误数值，检索与生成
        # 会读到错误数据，比入库失败更危险。因此任何数字行连同标签若整体放不进
        # 一个 chunk，直接抛异常，让入库方显式处理。
        for line in number_lines:
            s = line.strip()
            # 标签 + 这一整行数字都放不进一个 chunk → 无法无损切分，报错。
            if len(hdr) + len(s) > self.max_table_chars:
                raise ValueError(
                    f"表格原子单元超限且无法无损切分：标签「{label}」"
                    f"连同数字行共 {len(hdr) + len(s)} 字符，"
                    f"超过 max_table_chars={self.max_table_chars}。"
                    f"请增大 max_table_chars 或改用结构化表格解析。"
                )

        # 每个数字行连同标签都确认可无损放入一个 chunk，直接整行落盘。
        # （number_lines 里的数字行可能不止一行，逐行输出，均带前缀。）
        for line in number_lines:
            _emit(hdr + line.strip())
        return chunks

    # ---------------- 正文切分 ----------------
    def _split_text_part(self, text: str, file_name: str, page_no: int,
                         heading_stack: List[tuple]) -> List[Chunk]:
        """
        非表格区：识别标题 + 按段落切正文。

        关键：中文财报正文是「硬换行」的（一句话被拆成多行，行尾空格），
        连续的非标题行要合并成一个段落（软换行合并），标题行作为段落边界。
        """
        chunks: List[Chunk] = []
        lines = text.split("\n")

        # 累积当前段落（软换行合并）
        buf: List[str] = []

        def flush():
            nonlocal buf
            if buf:
                para = "".join(buf).strip()
                if para:
                    chunks.extend(self._split_paragraph(
                        para, file_name, page_no, heading_stack,
                    ))
                buf = []

        for line in lines:
            s = line.strip()
            if not s:
                # 空行 = 段落边界
                flush()
                continue

            level = detect_heading_level(s)
            if level > 0:
                # 标题：先 flush 之前的段落，再处理标题
                flush()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, s))
                chunks.append(Chunk(
                    text=s, file_name=file_name,
                    page_start=page_no, page_end=page_no,
                    heading_path=[h for l, h in heading_stack[:-1]],
                    chunk_type="heading",
                ))
            else:
                # 正文行：软换行合并（去掉行尾空格，直接拼接）
                buf.append(s)

        flush()
        return chunks

    def _split_paragraph(self, line: str, file_name: str, page_no: int,
                         heading_stack: List[tuple]) -> List[Chunk]:
        """单行正文（中文财报每行≈一句/半句）→ chunk。"""
        heading_path = [h for _, h in heading_stack]
        if len(line) <= self.chunk_size:
            return [Chunk(
                text=line, file_name=file_name,
                page_start=page_no, page_end=page_no,
                heading_path=heading_path, chunk_type="text",
            )]
        # 超长：按句子再切
        return self._split_long(line, file_name, page_no, heading_path)

    def _split_long(self, text: str, file_name: str, page_no: int,
                    heading_path: List[str]) -> List[Chunk]:
        """超长文本按句子切分，带句子边界重叠（chunk_overlap 生效）。

        两件事：
          1. 先按句子边界切，累积到 chunk_size 后切块；切块时回退
             chunk_overlap 个字符（对齐到句子边界）作为下一块的开头，
             让相邻 chunk 在语义上重叠，避免句子在边界处被截断丢上下文。
          2. 单个句子本身超过 chunk_size（如无句末标点的「子公司清单」），
             强制在硬上限处切，绝不整句塞进 buf 造成超长 chunk。
        """
        # 1. 先按句子边界拆，得到原子单元。每个单元带一个标记：是否为
        #    「硬切片段」。硬切片段（超长无标点句被 _hard_split_sentence
        #    强制截断的产物）不参与 overlap 叠加——它们本身已被硬截断、
        #    不含完整句末边界，叠 overlap 只会制造超长、没有语义收益。
        raw_sentences = re.split(r"(?<=[。！？；.!?;])", text)
        units: List[tuple] = []   # (text, is_hard)
        for sent in raw_sentences:
            s = sent.strip()
            if not s:
                continue
            if len(s) <= self.chunk_size:
                units.append((s, False))
            else:
                # 超长单句：硬切（优先句末标点/换行，否则硬截断）
                for part in self._hard_split_sentence(s):
                    units.append((part, True))

        if not units:
            return []

        chunks: List[Chunk] = []
        buf = ""
        for u, is_hard in units:
            if is_hard:
                # 硬切片段（超长无标点句被 _hard_split_sentence 截断的产物）：
                # 绝不叠 overlap（本身已被硬截断，叠了只会制造超长 chunk），
                # 但必须把它本身完整落盘——先清空旧 buf 再单独成块，绝不丢字。
                if buf.strip():
                    chunks.append(Chunk(
                        text=buf.strip(), file_name=file_name,
                        page_start=page_no, page_end=page_no,
                        heading_path=heading_path, chunk_type="text",
                    ))
                buf = ""
                chunks.append(Chunk(
                    text=u, file_name=file_name,
                    page_start=page_no, page_end=page_no,
                    heading_path=heading_path, chunk_type="text",
                ))
            elif len(buf) + len(u) <= self.chunk_size:
                buf += u
            else:
                if buf.strip():
                    chunks.append(Chunk(
                        text=buf.strip(), file_name=file_name,
                        page_start=page_no, page_end=page_no,
                        heading_path=heading_path, chunk_type="text",
                    ))
                # 重叠：仅当下一单元不是硬切片段时才叠加 overlap。
                # 边界修复：拼接前动态限制 overlap 的长度，保证 overlap + 当前句
                # 不突破 chunk_size。绝不能事后 [:chunk_size]（那会从尾部截断当前
                # 句，破坏句子完整性）。overlap 本质上只是上一块的尾巴，可安全裁短。
                remaining = self.chunk_size - len(u)
                overlap = self._overlap_tail(buf)
                if remaining <= 0:
                    overlap = ""
                else:
                    overlap = overlap[-remaining:]
                buf = overlap + u
        if buf.strip():
            chunks.append(Chunk(
                text=buf.strip(), file_name=file_name,
                page_start=page_no, page_end=page_no,
                heading_path=heading_path, chunk_type="text",
            ))
        return chunks

    def _hard_split_sentence(self, s: str) -> List[str]:
        """把一个超长句子（> chunk_size）强制切成 ≤ chunk_size 的片段。

        优先在句末标点（。；换行）处切，找不到才在 chunk_size 处硬截断。
        """
        parts: List[str] = []
        remaining = s
        while len(remaining) > self.chunk_size:
            # 在 [chunk_size*0.5, chunk_size] 区间内找最后一个句末标点/换行作为切点
            window = remaining[:self.chunk_size]
            cut = -1
            for m in re.finditer(r"[。；\n]", window):
                if m.start() >= self.chunk_size * 0.5:
                    cut = m.end()
            if cut == -1:
                # 没找到合适标点，硬截断
                cut = self.chunk_size
            parts.append(remaining[:cut])
            remaining = remaining[cut:]
        if remaining:
            parts.append(remaining)
        return parts

    def _overlap_tail(self, buf: str) -> str:
        """取 buf 末尾约 chunk_overlap 字符，对齐到句子边界，作为下一块开头。"""
        if not self.chunk_overlap or not buf:
            return ""
        start = max(0, len(buf) - self.chunk_overlap)
        tail = buf[start:]
        # 对齐到句子边界：从 tail 开头找第一个句末标点，从其后开始
        m = re.search(r"[。！？；.!?;]", tail)
        if m:
            return tail[m.end():]
        return tail
