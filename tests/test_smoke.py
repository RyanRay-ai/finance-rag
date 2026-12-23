"""
冒烟测试（smoke tests）—— 不改检索/切分/生成逻辑，只验证关键不变量。

三个用例：
    1. 切分器：表格「标签 + 数字」不拆散。
    2. 检索：三组 Top-K 口径一致。
    3. 配置：config 能加载、关键值就位。

运行（在 finance-rag/ 目录下）：
    python -m unittest tests.test_smoke -v
或（若装了 pytest）：
    python -m pytest tests/ -v

本文件只依赖标准库 unittest，避免引入新依赖。
"""

import os
import sys
import unittest

# 把项目根目录加入 sys.path，保证从任意 cwd 都能 import 到 config / data_layer / retrieval。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


class TestSplitter(unittest.TestCase):
    """切分器：表格「标签 + 数字」不拆散。"""

    def _split(self, table_text):
        from data_layer.splitter import HierarchicalSplitter
        splitter = HierarchicalSplitter(chunk_size=1000, chunk_overlap=100)
        return splitter._split_table(table_text, "test.pdf", 1, [])

    def test_label_and_number_same_chunk(self):
        """「营业收入」标签与紧跟数字必须落在同一个 chunk 内。

        红线（避坑总手册 🟠）：切分点只能落在标签行之前，绝不落在标签和数字之间。
        """
        chunks = self._split("营业收入\n1,234,567.89\n净利润\n987,654.32")
        self.assertTrue(chunks, "表格切分应至少产出一个 chunk")
        hit = any(
            "营业收入" in c.text and "1,234,567.89" in c.text
            for c in chunks
        )
        self.assertTrue(hit, "标签「营业收入」与数字 1,234,567.89 被拆散了")

    def test_two_labels_stay_intact(self):
        """多组标签+数字，每组都不拆散。"""
        chunks = self._split(
            "营业收入\n1,234,567.89\n归属于上市公司股东的净利润\n987,654.32"
        )
        self.assertTrue(
            any("营业收入" in c.text and "1,234,567.89" in c.text for c in chunks)
        )
        self.assertTrue(
            any("归属于上市公司股东的净利润" in c.text and "987,654.32" in c.text for c in chunks)
        )

    def test_split_long_no_text_loss(self):
        """超长无标点句的硬切不得静默丢失正文（回归 P0：丢字 bug）。

        构造「短句 + 超长无标点句」的混合输入，验证 _split_long 产出的
        所有 chunk 文本拼接后与原始输入完全一致（字符级零丢失）。
        """
        from data_layer.splitter import HierarchicalSplitter

        splitter = HierarchicalSplitter(chunk_size=100, chunk_overlap=20)
        cases = [
            "开头。" + "甲" * 250 + "结尾",
            "甲" * 250,
            "开头。" + "甲" * 250 + "。" + "乙" * 250 + "。",
        ]
        for text in cases:
            chunks = splitter._split_long(text, "test.pdf", 1, [])
            joined = "".join(c.text for c in chunks)
            self.assertEqual(
                joined, text,
                f"切分丢失正文：输入 {len(text)} 字符，输出 {len(joined)} 字符，"
                f"丢 {len(text) - len(joined)} 字符",
            )

    def test_split_long_max_len(self):
        """超长无标点句硬切后，每个 chunk 不得超过 chunk_size。"""
        from data_layer.splitter import HierarchicalSplitter

        splitter = HierarchicalSplitter(chunk_size=100, chunk_overlap=20)
        text = "开头。" + "甲" * 250 + "。" + "乙" * 250 + "。"
        for c in splitter._split_long(text, "test.pdf", 1, []):
            self.assertLessEqual(
                len(c.text), 100,
                f"chunk 超长：{len(c.text)} 字符",
            )

    def test_table_unit_overlong_raises(self):
        """单个「标签 + 超长数字」无法无损切分时，应明确抛异常而非拆坏数字。"""
        from data_layer.splitter import HierarchicalSplitter

        splitter = HierarchicalSplitter(chunk_size=100, chunk_overlap=20)
        # 标签 + 210 位数字，远超 max_table_chars=100，无法无损放入一个 chunk。
        unit = ["营业收入", "1,234,567,890" * 20]
        with self.assertRaises(ValueError):
            splitter._hard_split_table_unit(unit, "test.pdf", 1, [])


class TestRetrieval(unittest.TestCase):
    """检索：三组 Top-K 口径一致（离线验证 BM25 单路 + RRF 融合）。"""

    def test_topk_consistent(self):
        from config import settings
        from retrieval.bm25 import BM25Retriever
        from retrieval.fusion import rrf_fusion

        chunks = [
            {"id": f"c{i}", "text": t, "meta": {}}
            for i, t in enumerate([
                "公司营业收入稳步增长，净利润同比提升。",
                "报告期内公司实现归属于上市公司股东的净利润为正。",
                "公司研发投入持续加大，费用率有所上升。",
                "经营活动产生的现金流量净额为正值。",
                "公司资产负债率保持在合理水平。",
                "管理层讨论与分析：经营情况回顾。",
            ])
        ]

        bm25 = BM25Retriever()
        bm25.build(chunks)

        k = settings.RERANK_TOP_N  # 统一 Top-K = 5
        bm25_hits = bm25.search("营业收入 净利润", top_k=k)
        self.assertEqual(len(bm25_hits), k, f"BM25 单路应返回 {k} 条")

        fused = rrf_fusion([bm25_hits], k=settings.RRF_K, top_n=k)
        self.assertEqual(len(fused), k, f"统一 Top-K 应为 {k} 条")
        self.assertLessEqual(len(fused), len(bm25_hits))


class TestConfig(unittest.TestCase):
    """配置：config 能加载、关键常量就位、死配置已删除。"""

    def test_config_loads(self):
        from config import settings

        self.assertEqual(settings.CHAT_MODEL_NAME, "qwen4-max")
        self.assertEqual(settings.EMBEDDING_MODEL_NAME, "text-embedding-v4")
        self.assertEqual(settings.CHUNK_SIZE, 1000)
        self.assertEqual(settings.CHUNK_OVERLAP, 100)
        self.assertEqual(settings.VECTOR_TOP_K, 10)
        self.assertEqual(settings.BM25_TOP_K, 30)
        self.assertEqual(settings.RRF_TOP_N, 20)
        self.assertEqual(settings.RERANK_TOP_N, 5)
        self.assertIsInstance(settings.MAX_CONTEXT_CHARS, int)
        self.assertGreater(settings.MAX_CONTEXT_CHARS, 0)

    def test_dead_config_removed(self):
        from config import settings
        # 死配置 RERANK_CANDIDATE_N 应已删除（避免残留 import）。
        self.assertFalse(
            hasattr(settings, "RERANK_CANDIDATE_N"),
            "RERANK_CANDIDATE_N 应已删除，请勿残留",
        )


if __name__ == "__main__":
    unittest.main()
