# finance-rag

上市公司财报领域的 RAG（检索增强生成）知识库问答系统。

把 PDF 年报/季报解析成结构化文本，用「BM25 + 向量」双路召回、RRF 融合、bge-reranker 精排，
再交给大模型（qwen4-max）带引用来源地回答问题。

---

## 项目简介

- **语料**：上市公司财报 PDF（年报/季报），当前语料为 **20078 条 chunk**（标题前缀已进检索文本的版本）。
- **语料说明**：评测所用 30 篇为公开披露财报（金花股份 13 篇、同仁堂 17 篇）；原始 PDF 因体积与版权原因不随仓库分发，可自备财报后经 `/ingest` 入库重建索引。
- **检索**：BM25（中文 bigram 关键词）+ 向量（text-embedding-v4 语义）双路召回，RRF 融合（向量路 Top-10 + BM25 路 Top-30 → RRF 融合取 Top-20 → 重排精选取 Top-5）。
- **重排**：本地 bge-reranker-base（CPU/GPU），对融合候选精排。
- **生成**：qwen4-max（OpenAI 兼容协议），基于精选上下文回答并给出引用来源。
- **接入**：FastAPI 提供 `/ingest`（入库）、`/chat`（问答）、`/chat/stream`（SSE 流式）、`/health`（健康检查）。

## 六层架构

```
config           配置层 —— 所有模型名/切分参数/检索参数/Prompt 的唯一入口
data_layer       数据层 —— PDF 解析(parser)、页眉清洗(cleaner)、分层切分(splitter)、向量化+入库(vectorstore)
retrieval        检索层 —— BM25(bm25) + 向量(vector) 双路召回 + RRF 融合(fusion)，统一门面(retriever)
rerank           重排层 —— bge-reranker 本地精排（预留百炼在线 rerank）
orchestration    编排层 —— query 改写 + 完整问答主流程(pipeline)，LLM 调用(llm)
api              接入层 —— FastAPI：/ingest /chat /chat/stream /health
eval             评测层 —— 召回/可用率评测(run_eval) + 报告生成(gen_report) + 重排评测(rerank_eval)
```

技术栈：

| 组件 | 选型 |
|---|---|
| LLM | qwen4-max（OpenAI 兼容协议） |
| Embedding | text-embedding-v4（DashScope） |
| 重排 | bge-reranker-base（本地，FlagEmbedding） |
| 关键词检索 | rank-bm25（中文 bigram） |
| 向量库 | Chroma |

## 快速开始

### 1. 环境

项目在 Python 3.11 + conda 下开发，建议新建独立环境：

```bash
conda create -n finance-rag python=3.11 -y
conda activate finance-rag
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

> 注意：FlagEmbedding 依赖树较深，若 pip 依赖回溯卡死，可逐版本安装并加 `--no-deps`。

### 3. 配置 Key

```bash
cp .env.example .env
# 编辑 .env，填入阿里云百炼 workspace API Key（sk-ws-...）
```

`DASHSCOPE_API_KEY` 从阿里云百炼控制台获取。缺 key 时 `/health` 会报告
`dashscope_api_key_configured=false`，问答/入库会返回 502。

### 4. 启动服务

```bash
conda run -n finance-rag uvicorn api.main:app --host 127.0.0.1 --port 8000
```

启动后访问 `http://127.0.0.1:8000/docs`（Swagger 交互式文档）。

### 5. 评测

```bash
# 完整评测（含 LLM，30 题 × 3 组，约 20 分钟）
python eval/run_eval.py

# 只测检索召回（省 API，但会覆盖 评测结果.json —— 先备份！）
python eval/run_eval.py --no-llm

# 快速冒烟（前 5 题）
python eval/run_eval.py --limit 5 --no-llm

# 从 json 重新生成报告
python eval/gen_report.py
```

### 6. 冒烟测试

```bash
python -m unittest tests.test_smoke -v
```

## 评测结果

> 锁定的语料版本：**20078 chunks**（30 篇财报，标题前缀已进检索文本）。三组消融统一 Top-K=5。

| 指标  | 纯向量   | 双路（向量+BM25） | 双路 + 重排 |
| --- | ----- | ----------- | ------- |
| 召回率 | 26.7% | 56.7%       | 66.7%   |
| 可用率 | 10.0% | 23.3%       | 26.7%   |

结论（动态计算，见 `eval/gen_report.py`）：双路召回相对纯向量召回提升明显（26.7% → 56.7%），
重排在此基础上进一步提升召回（→66.7%，多命中 2 题），并改善答案可用率（→26.7%）。
注：召回池加宽到「向量 Top-10 + BM25 Top-30 → RRF 融合 Top-20 → 重排 Top-5」后，
重排组召回率由 60.0% 提升到 66.7%；可用率因 LLM 生成存在抽样波动，以当次 `run_eval.py` 输出为准。

## 测试

`tests/test_smoke.py` 提供三个不变量冒烟测试：

- 切分器：表格「标签 + 数字」不拆散。
- 检索：三组消融 Top-K 口径一致。
- 配置：`config` 正常加载、关键常量就位。

## License

[MIT](./LICENSE)
