"""
配置层（Config Layer）—— 唯一的配置入口。

配置原则：
    模型名、切分参数、Prompt、检索参数全部集中到这里，不写死、不散落。
    任何业务模块只从这里 import，不允许在自己文件里重复定义 base_url / api_key / 模型名。

沿用现有基础设施（改动最小）：
    LLM        -> 阿里云百炼 qwen3-max
    Embedding  -> text-embedding-v4（DashScope）
    向量库     -> Chroma
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------
# 项目根目录 = 本文件上两级（finance-rag/）
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 加载项目根目录下的 .env（若存在），让 README 的 .env 配置流程真正生效。
# 放在读取任何环境变量之前；已存在的系统环境变量优先级更高（不覆盖）。
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except Exception:
    # python-dotenv 未安装或 .env 缺失时静默降级，不影响系统环境变量方式。
    pass

# 数据目录：财报 PDF / docx / txt 原始语料放这里
DATA_DIR = PROJECT_ROOT / "data"
# 原始文档目录（阶段 1 会用到）
RAW_DOCS_DIR = DATA_DIR / "raw"
# 向量库持久化目录
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma_db"
# 去重记录文件（md5 去重，沿用现有 demo 的思路）
MD5_PATH = PROJECT_ROOT / "data" / "md5.text"

# ---------------------------------------------------------------------------
# 阿里云百炼（DashScope）
# ---------------------------------------------------------------------------
# API Key 从环境变量读取，不硬编码进代码。
# 使用前请在系统环境变量里设置 DASHSCOPE_API_KEY（百炼控制台获取）。
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

# LLM 模型名
CHAT_MODEL_NAME = "qwen4-max"

# Embedding 模型名
EMBEDDING_MODEL_NAME = "text-embedding-v4"

# ---------------------------------------------------------------------------
# 切分参数（沿用现有 RecursiveCharacterTextSplitter）
# 阶段 1 会在此基础上改造成「分层切分器（标题/段落/语义边界）」
# ---------------------------------------------------------------------------
CHUNK_SIZE = 1000            # 单个文本块最大长度（字符）
CHUNK_OVERLAP = 100          # 相邻块之间的重叠长度（字符）

# ---------------------------------------------------------------------------
# 检索参数（阶段 2：BM25 + 向量 双路召回 + RRF 融合）
# ---------------------------------------------------------------------------
# 向量库
COLLECTION_NAME = "finance_rag"

# 每个问题在向量库中召回的数量（语义匹配）
VECTOR_TOP_K = 10
# 每个问题在 BM25 索引中召回的数量（关键词匹配）
BM25_TOP_K = 30

# RRF（Reciprocal Rank Fusion）融合参数
#   RRF 公式：score(d) = Σ_{each ranker} 1 / (k + rank(d))
#   k 越大，排名靠后的文档得分差异越小（越"温和"）；常用 k = 60。
RRF_K = 60
# 融合后最终返回给下游（重排/生成）的 Top-N 数量
# 注意：召回池（VECTOR_TOP_K + BM25_TOP_K）必须明显大于本值，
#       RRF 才真正起到「从多路候选中筛选」的作用；否则等于把两路结果并起来原样返回。
RRF_TOP_N = 20

# 双路召回开关：均为 True 时走双路 + RRF；单独关闭某一路可做消融实验。
ENABLE_VECTOR = True
ENABLE_BM25 = True

# ---------------------------------------------------------------------------
# 重排参数（阶段 3：bge-reranker 精排）
# ---------------------------------------------------------------------------
# 重排总开关：False 时跳过重排，直接返回 RRF 融合结果（等价阶段 2 行为）。
ENABLE_RERANK = True

# 重排后端：本地模型 / 百炼在线 rerank。
#   "local"  -> 本地部署 bge-reranker-base（约 1.1GB，需 GPU/CPU，离线可用，默认）
#   "bailian"-> 阿里云百炼在线 rerank API（按量计费，需 DASHSCOPE_API_KEY，降级/对比用）
# 预留双开关，便于将来降级到在线服务或做「本地 vs 在线」效果对比。
RERANK_BACKEND = "local"   # 可选 "local" / "bailian"

# 本地重排模型名（FlagEmbedding 加载，走 HuggingFace 缓存）
RERANK_MODEL_NAME = "BAAI/bge-reranker-base"

# 精排后返回给下游（生成层）的最终 Top-N 数量。
RERANK_TOP_N = 5

# 本地 reranker 是否用 fp16 推理（有 CUDA 时更快、省显存；CPU 时自动忽略）。
RERANK_USE_FP16 = True

# 百炼在线 rerank 模型名（仅 RERANK_BACKEND="bailian" 时使用）
RERANK_BAILIAN_MODEL_NAME = "gte-rerank"

# ---------------------------------------------------------------------------
# 编排层参数（阶段 4：query 改写 + 完整问答主流程）
# ---------------------------------------------------------------------------
# query 改写总开关：False 时跳过改写，直接用原始问题检索（等价阶段 3 行为）。
ENABLE_QUERY_REWRITE = True

# 改写 LLM 的温度（低一点，改写要忠实、稳定，不要发散）
QUERY_REWRITE_TEMPERATURE = 0.2

# ---------------------------------------------------------------------------
# 生成参数（阶段 4：LLM 生成答案，带引用来源）
# ---------------------------------------------------------------------------
# 生成温度：回答要基于资料、克制，别发散
GENERATE_TEMPERATURE = 0.3

# 生成超时（秒），避免 LLM 卡住拖垮接口
GENERATE_TIMEOUT = 60

# 拼进 prompt 的参考资料字符保护上限（超过则从尾部砍掉来源）。
# 注意：这是「字符」不是「token」，中英文 token 密度不同，不能当 token 预算用。
MAX_CONTEXT_CHARS = 6000

# embedding 单批超时（秒）与失败重试次数
EMBEDDING_TIMEOUT = 30
EMBEDDING_MAX_RETRY = 3

# ---------------------------------------------------------------------------
# 会话配置（沿用现有 demo 的 session 思路）
# ---------------------------------------------------------------------------
SESSION_CONFIG = {
    "configurable": {
        "session_id": "user_001",
    }
}
