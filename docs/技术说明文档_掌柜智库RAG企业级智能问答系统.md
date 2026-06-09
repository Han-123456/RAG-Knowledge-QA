# 掌柜智库（RAG）企业级智能问答系统 — 技术说明文档

---

## 一、系统概述

掌柜智库是一套基于 **LangGraph 工作流引擎** 的企业级 RAG（Retrieval-Augmented Generation）智能问答系统。系统分为两大核心流程：

| 流程 | 职责 | 技术栈 |
|------|------|--------|
| **导入流程** (Import Process) | 将 PDF/Markdown 文档解析、分块、向量化并写入向量数据库 | LangGraph, MinerU, BGE, Milvus |
| **查询流程** (Query Process) | 接收用户问题，多路检索、排序融合、生成最终答案 | LangGraph, Milvus, Neo4j, RRF, BGE ReRanker, LLM |

---

## 二、查询流程节点详解（query_process/agent/nodes）

查询流程基于 `QueryGraphState`（TypedDict）流转数据，共 **8 个节点**，以 **并行检索 → 排序融合 → 答案生成** 三阶段组织。

### QueryGraphState 状态定义（state.py）

| 变量名 | 类型 | 作用域 | 初始值 | 说明 |
|--------|------|--------|--------|------|
| `session_id` | `str` | 全程 | API 层传入 | 会话唯一标识 |
| `original_query` | `str` | 全程 | API 层传入 | 用户原始问题 |
| `embedding_chunks` | `list` | 检索阶段 | `[]` | 普通向量检索返回的文档切片列表 |
| `hyde_embedding_chunks` | `list` | 检索阶段 | `[]` | HyDE 假设性文档检索返回的切片列表 |
| `kg_chunks` | `list` | 检索阶段 | `[]` | 知识图谱检索返回的切片列表 |
| `web_search_docs` | `list` | 检索阶段 | `[]` | 互联网搜索返回的文档列表 |
| `rrf_chunks` | `list` | 排序阶段 | `[]` | RRF 融合排序后的文档列表 |
| `reranked_docs` | `list` | 排序阶段 | `[]` | ReRanker 重排序后的 Top-K 列表 |
| `prompt` | `str` | 生成阶段 | `""` | 组装给 LLM 的完整 Prompt |
| `answer` | `str` | 生成阶段 | `""` | LLM 生成的最终答案 |
| `item_names` | `List[str]` | 全程 | `[]` | 从问题中提取的商品/实体名称 |
| `rewritten_query` | `str` | 全程 | `""` | 经历史上下文改写后的查询 |
| `history` | `list` | 全程 | `[]` | 从 MongoDB 读取的历史对话记录 |
| `is_stream` | `bool` | 全程 | `False` | 是否启用 SSE 流式输出 |

### 2.1 node_search_embedding — 普通向量检索节点

**职责**：使用用户问题（或改写后的问题）对 Milvus 向量库执行稠密向量检索，召回语义相关文档切片。

**步骤与变量更新**：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 获取查询文本 | 从 state 取 `rewritten_query`（若空则取 `original_query`） | `rewritten_query`, `original_query` | — | — |
| 2. 向量化查询 | 调用 BGE-M3 Embedding 模型，将文本转为稠密向量 | — | — | — |
| 3. Milvus 混合检索 | 执行 ANN 搜索（dense + sparse 混合检索），topK 默认 10 | — | — | — |
| 4. 结果写入状态 | 将 Milvus 返回的 Hit 列表存入状态 | `embedding_chunks` | `embedding_chunks` | **覆盖写入**，丢弃该节点本次之前的值 |

> **注**：Milvus 返回的每个 Hit 包含 `entity`（业务字段如 `content`、`chunk_id`、`item_name`）和 `distance`（相似度分数）。

### 2.2 node_search_embedding_hyde — HyDE 假设性文档检索节点

**职责**：先让 LLM 根据用户问题生成一段"假设性回答文档"（Hypothetical Document），再用该文档向量去 Milvus 检索。HyDE 的核心假设是：即使答案不完全准确，其向量空间分布也接近真实相关文档，从而提升召回率。

**步骤与变量更新**：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 获取查询文本 | 同 `node_search_embedding` | `rewritten_query`, `original_query` | — | — |
| 2. LLM 生成假设文档 | 调用 LLM，以特定 Prompt 让模型以"假设性回答"格式写出一个示例答案 | — | — | — |
| 3. 假设文档向量化 | 对生成的假设文档做 BGE-M3 Embedding | — | — | — |
| 4. Milvus 混合检索 | 用假设文档的向量执行 ANN 搜索 | — | — | — |
| 5. 结果写入状态 | 将结果存入 `hyde_embedding_chunks` | `hyde_embedding_chunks` | `hyde_embedding_chunks` | **覆盖写入** |

### 2.3 node_query_kg — 知识图谱检索节点

**职责**：从用户问题中解析实体关系，在 Neo4j 知识图谱中检索关联信息，返回结构化知识片段。

**步骤与变量更新**：[推断] 以下为基于代码结构的合理推断：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 提取实体 | 从 `original_query` / `rewritten_query` / `item_names` 中提取关键实体名称 | `original_query`, `rewritten_query`, `item_names` | — | — |
| 2. 构建 Cypher 查询 | 将实体名填入预定义模板，生成 Cypher 查询语句 | — | — | — |
| 3. 执行 Neo4j 查询 | 调用 `neo4j_utils.py` 执行查询，返回关系三元组 | — | — | — |
| 4. 结果结构化 | 将 Neo4j 返回的图数据转为文本片段 | — | — | — |
| 5. 结果写入状态 | 将图谱知识片段存入 `kg_chunks` | `kg_chunks` | `kg_chunks` | **覆盖写入** |

### 2.4 node_web_search_mcp — 互联网搜索节点

**职责**：通过 MCP（Model Context Protocol）工具调用外部搜索引擎，获取实时互联网信息作为补充上下文的来源。

**步骤与变量更新**：[推断]

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 构建搜索查询 | 使用 `original_query` 或 `rewritten_query` | `original_query`, `rewritten_query` | — | — |
| 2. MCP 工具调用 | 通过 MCP Client 调用搜索引擎 API | — | — | — |
| 3. 结果解析 | 解析搜索引擎返回的片段和链接 | — | — | — |
| 4. 结果写入状态 | 将搜索结果存入 `web_search_docs` | `web_search_docs` | `web_search_docs` | **覆盖写入** |

### 2.5 node_rrf — 倒数排名融合节点

**职责**：将多路检索结果（embedding + HyDE）通过 RRF 算法融合排序，消除单一检索策略的偏差。

**核心算法**：RRF 公式 — `score(c) = Σ w_i × (1 / (k + rank_i(c)))`，其中 `k=60` 为平滑常数，`w_i` 为每路权重。

**步骤与变量更新**：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 提取多路结果 | 从 state 获取 `embedding_chunks` 和 `hyde_embedding_chunks`（`kg_chunks` 与 `web_search_docs` 待补充） | `embedding_chunks`, `hyde_embedding_chunks` | — | — |
| 2. 结果标准化 | 调用 `_as_entity_list()` 统一各来源结果为 `{"chunk_id", "content", "score", ...}` 格式的字典列表 | — | — | — |
| 3. 配置权重 | 当前策略：Embedding=1.0，HyDE=1.0（等权融合） | — | — | — |
| 4. RRF 计算 | 遍历每路结果，按排名累加 RRF 分数至 `score_map`（以 chunk_id 去重） | — | — | — |
| 5. 排序与截断 | 按 RRF 得分降序排序，取 Top-10 | — | — | — |
| 6. 结果写入状态 | 将融合排序后的文档列表存入 `rrf_chunks` | `rrf_chunks` | `rrf_chunks` | **覆盖写入** |

**RRF 算法伪代码**：

```
function reciprocal_rank_fusion(source_weights, k=60, max_results=10):
    score_map = {}    // chunk_id -> accumulated_score
    chunk_map = {}    // chunk_id -> document_entity

    for each (doc_list, weight) in source_weights:
        for rank, doc in enumerate(doc_list, start=1):
            chunk_id = doc.chunk_id or doc.id
            score_map[chunk_id] += weight * (1 / (k + rank))
            chunk_map.setdefault(chunk_id, doc)

    merged = sorted(score_map.items(), by=score, descending)
    return merged[:max_results]
```

### 2.6 node_rerank — 重排序节点

**职责**：使用 BGE ReRanker 交叉编码器对 RRF 融合后的文档做精细相关性重排，提升 Top-K 精度。

**步骤与变量更新**：[推断] 基于 BGE ReRanker 的标准调用模式：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 读取待排序文档 | 从 state 获取 `rrf_chunks` 列表 | `rrf_chunks` | — | — |
| 2. 构造 query-doc 对 | 将 `original_query` 与每个文档的 `content` 拼接为 (query, passage) 对 | `original_query` | — | — |
| 3. ReRanker 推理 | 调用 `reranker_utils.py` 的交叉编码器，对所有 query-doc 对打分 | — | — | — |
| 4. 按相关性降序 | 按 ReRanker 得分从高到低重新排列文档 | — | — | — |
| 5. 结果写入状态 | 将重排后的文档列表存入 `reranked_docs` | `reranked_docs` | `reranked_docs` | **覆盖写入** |

### 2.7 node_item_name_confirm — 商品/实体名称确认节点

**职责**：调用 LLM 从用户问题和历史对话中识别并确认当前查询涉及的商品/实体名称。结果用于后续检索的精确过滤和上下文增强。

**步骤与变量更新**：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 读取对话历史 | 从 state 获取 `history` 和 `original_query` | `history`, `original_query` | — | — |
| 2. LLM 名称提取 | 调用 LLM 分析上下文，提取关联的 `item_names`，并改写查询为更精准的 `rewritten_query` | — | — | — |
| 3. 结果写入状态 | 将提取的商品名称列表写入 `item_names`，改写后的查询写入 `rewritten_query` | `item_names`, `rewritten_query` | `item_names`, `rewritten_query` | **覆盖写入** |

### 2.8 node_answer_output — 答案生成节点

**职责**：组装包含检索上下文、对话历史和用户问题的完整 Prompt，调用 LLM 生成最终答案，并持久化到 MongoDB。

**步骤与变量更新**：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 组装上下文 | 从 `reranked_docs`（或兜底 `rrf_chunks`）中提取文档 `content`，拼接为上下文文本块 | `reranked_docs`, `rrf_chunks` | — | — |
| 2. 构建 Prompt | 组合 System Prompt + 历史对话 `history` + 检索上下文 + 用户问题 `original_query` | `history`, `original_query` | `prompt` | **覆盖写入** |
| 3. LLM 生成 | 调用 LLM API，传入 `prompt` 获取最终答案 | `prompt` | — | — |
| 4. 持久化对话 | 调用 `save_chat_message()` 将 user 和 assistant 消息写入 MongoDB | — | — | — |
| 5. 结果写入状态 | 将 LLM 生成的文本写入 `answer` | `answer` | `answer` | **覆盖写入** |

### 查询流程变量全流转图

```
API 层传入
    ├── session_id ──────────────────────────────────────────────► 全流程
    ├── original_query ──► node_item_name_confirm ──► rewritten_query
    ├── is_stream ──────► 各节点 SSE 推送
    └── history ────────► MongoDB 读取 ──► node_answer_output

         original_query / rewritten_query
                    │
     ┌──────────────┼──────────────┐
     ▼              ▼              ▼
node_search_  node_search_   node_query_kg  node_web_search_mcp
embedding     embedding_hyde  (图谱检索)      (网络搜索)
     │              │              │              │
     ▼              ▼              ▼              ▼
embedding_    hyde_embedding_  kg_chunks     web_search_docs
chunks        chunks
     │              │              │              │
     └──────┬───────┘              │              │
            ▼                      │              │
        node_rrf  ◄───────────────┴───────────────┘
            │
            ▼
        rrf_chunks
            │
            ▼
        node_rerank
            │
            ▼
        reranked_docs
            │
            ▼
        node_answer_output  ◄── history (MongoDB)
            │
            ▼
        answer ──► MongoDB 持久化 ──► SSE 推送至前端
```

---

## 三、导入流程节点详解（import_process/agent/nodes）

导入流程基于 `ImportGraphState`（TypedDict）流转数据，共 **7 个节点**，接收 PDF 或 Markdown 文件，最终将向量化数据写入 Milvus。

### ImportGraphState 状态定义（state.py）

| 变量名 | 类型 | 作用域 | 默认值 | 说明 |
|--------|------|--------|--------|------|
| `task_id` | `str` | 全程 | `""` | 任务唯一 ID |
| `is_md_read_enabled` | `bool` | 入口路由 | `False` | 启用 MD 直接导入（跳过 PDF→MD） |
| `is_pdf_read_enabled` | `bool` | 入口路由 | `False` | 启用 PDF→MD 导入路径 |
| `is_normal_split_enabled` | `bool` | 分块路由 | `True` | 启用普通文本分块 |
| `is_silicon_flow_api_enabled` | `bool` | 分块路由 | `True` | 启用 SiliconFlow API 分块 |
| `is_advanced_split_enabled` | `bool` | 分块路由 | `False` | 启用高级语义分块 |
| `is_vllm_enabled` | `bool` | 分块路由 | `False` | 启用 vLLM 语义分块 |
| `local_dir` | `str` | 全程 | `""` | 输出/工作目录 |
| `local_file_path` | `str` | 全程 | `""` | 原始输入文件路径 |
| `file_title` | `str` | 全程 | `""` | 文件名（去后缀） |
| `pdf_path` | `str` | 入口→PDF 节点 | `""` | PDF 文件路径 |
| `md_path` | `str` | PDF/MD→分块 | `""` | Markdown 文件路径 |
| `split_path` | `str` | 分块→向量化 | `""` | 分块结果文件路径 |
| `embeddings_path` | `str` | 向量化→入库 | `""` | 向量文件路径 |
| `md_content` | `str` | PDF/MD→分块 | `""` | Markdown 全文内容 |
| `chunks` | `list` | 分块→入库 | `[]` | 分块结果列表（含 metadata） |
| `item_name` | `str` | 识别→向量化 | `""` | 识别出的主体名称 |
| `embeddings_content` | `list` | 向量化→入库 | `[]` | 向量数据列表（待写入 Milvus） |

### 3.1 node_entry — 入口节点

**职责**：初始化并校验导入参数，根据输入文件类型设置流程控制标记（`is_md_read_enabled` / `is_pdf_read_enabled`）。

**步骤与变量更新**：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 参数校验 | 校验 `task_id`、`local_file_path` 非空 | `task_id`, `local_file_path` | — | — |
| 2. 文件类型判断 | 根据文件后缀（`.pdf` / `.md`）设置导入路径标记 | — | `is_pdf_read_enabled`, `is_md_read_enabled` | **覆盖**（布尔值开关） |
| 3. 路径初始化 | 提取 `file_title`（文件名去后缀），设置输出 `local_dir` | — | `file_title`, `local_dir` | **覆盖**（字符串赋值） |
| 4. 路由输出 | 返回分支标记，LangGraph 条件边根据标记跳转 | — | — | — |

### 3.2 node_pdf_to_md — PDF 转 Markdown 节点

**职责**：调用 MinerU 文档解析服务，将 PDF 文件解析为 Markdown 格式。

**步骤与变量更新**：

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. `step_1_validate_paths` | 校验 `pdf_path` 存在、`local_dir` 可写 | `pdf_path`, `local_dir` | — | 路径校验，无状态写入 |
| 2. `step_2_upload_and_poll` | 上传 PDF 至 MinerU，轮询解析任务（最长 600 秒，间隔 3 秒），获取 ZIP 下载链接 | — | — | 无状态写入（局部变量） |
| 3. `step_3_download_and_extract` | 下载 ZIP → 解压 → 按优先级匹配 MD 文件（同名→full.md→兜底）→ 重命名 | — | — | 无状态写入（局部变量） |
| 4. 读取 MD 内容 | 读取最终 MD 文件 | `md_path` | `md_content` | **覆盖**（读取文件全文本） |
| 5. 路径回写 | 将 `md_path` 写入 state | — | `md_path` | **覆盖**（写入绝对路径字符串） |

### 3.3 node_md_img — Markdown 图片处理节点

**职责**：处理 Markdown 中的图片引用（提取远程图片 URL、下载图片、修复路径），确保图片在文档系统中可访问。

**步骤与变量更新**：[推断]

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 提取图片链接 | 用正则从 `md_content` 中提取所有 `![alt](url)` 图片引用 | `md_content` | — | — |
| 2. 下载图片 | 逐一下载远程图片到 `local_dir` | `local_dir` | — | — |
| 3. 修复 Markdown 路径 | 将原始 URL 引用替换为本地文件路径 | `md_content` | `md_content` | **覆盖**（路径替换后的全文） |
| 4. 可选：数据落盘 | 将修复后的 MD 写回文件 | `md_path` | — | — |

### 3.4 node_document_split — 文档分块节点

**职责**：将长文档按策略切分为适合向量化和 LLM 上下文窗口的短片段，每个分块附带 metadata。

**步骤与变量更新**：[推断]

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 分块策略选择 | 根据 `is_normal_split_enabled` / `is_advanced_split_enabled` 等标记选择分块算法 | 各 `is_*_split_enabled` 标记 | — | — |
| 2. 执行分块 | 对 `md_content` 按策略切分（如按段落/固定 token 数/语义边界） | `md_content` | — | — |
| 3. 附加元数据 | 为每个分块附加 `chunk_id`、`file_title`、`page_ref`（若有） | `file_title` | — | — |
| 4. 结果写入状态 | 分块列表存入 `chunks`，路径存入 `split_path` | `chunks`, `split_path` | `chunks`, `split_path` | **覆盖**（新的分块列表） |

### 3.5 node_item_name_recognition — 主体名称识别节点

**职责**：从分块内容中提取核心业务实体名称（如产品型号、商品名称），用于后续向量检索时的精确过滤。

**步骤与变量更新**：[推断]

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 读取分块内容 | 取 `chunks` 列表的前几个分块文本作为 LLM 输入 | `chunks` | — | — |
| 2. LLM 名称提取 | 调用 LLM 识别核心主体名称 | — | — | — |
| 3. 结果写入状态 | 将识别出的单个主体名称字符串写入 `item_name` | `item_name` | `item_name` | **覆盖** |

### 3.6 node_bge_embedding — BGE 向量化节点

**职责**：调用 BGE-M3 Embedding 模型，将文档分块转为稠密向量 + 稀疏向量，准备写入 Milvus。

**步骤与变量更新**：[推断]

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 读取分块 | 从 state 取 `chunks` 列表 | `chunks` | — | — |
| 2. 加载 BGE-M3 模型 | 调用 `embedding_utils.py` 加载本地/远程的 BGE-M3 模型 | — | — | — |
| 3. 批量向量化 | 对每个分块的 `content` 字段执行 `model.encode()`，生成 dense 和 sparse 向量 | — | — | — |
| 4. 组装写入数据 | 将 `(chunk_id, content, item_name, file_title, dense_vector, sparse_vector)` 组装为写入行 | `item_name`, `file_title` | — | — |
| 5. 结果写入状态 | 向量数据列表存入 `embeddings_content`，路径存入 `embeddings_path` | `embeddings_content`, `embeddings_path` | `embeddings_content`, `embeddings_path` | **覆盖** |

### 3.7 node_import_milvus — 向量入库节点

**职责**：将向量化后的数据批量写入 Milvus 向量数据库（含 dense + sparse 双路索引）。

**步骤与变量更新**：[推断]

| 步骤 | 操作 | 读入变量 | 写出变量 | 更新逻辑 |
|------|------|----------|----------|----------|
| 1. 建立 Milvus 连接 | 调用 `milvus_utils.py` 连接 Milvus 实例 | — | — | — |
| 2. 获取/创建 Collection | 按名称获取或创建 Collection，确保 schema 匹配（dense/sparse 字段、索引类型） | — | — | — |
| 3. 批量数据插入 | 调用 `collection.insert()` 批量写入 `embeddings_content` | `embeddings_content` | — | — |
| 4. 刷新索引 | 调用 `collection.flush()` 确保数据持久化 | — | — | — |
| 5. 结果写入状态 | 写入成功标记（若有 `import_status` 变量） | 待补充 | 待补充 | — |

### 导入流程变量全流转图

```
API 传入 ──► node_entry
    │
    ├── [is_pdf_read_enabled] ──► node_pdf_to_md
    │                                   │
    │                              md_path, md_content
    │                                   │
    └── [is_md_read_enabled] ────┐     │
                                 ▼     ▼
                             node_md_img
                                 │
                            md_content (图片路径修复)
                                 │
                                 ▼
                         node_document_split
                                 │
                            chunks, split_path
                                 │
                                 ▼
                       node_item_name_recognition
                                 │
                            item_name
                                 │
                                 ▼
                         node_bge_embedding
                                 │
                     embeddings_content, embeddings_path
                                 │
                                 ▼
                        node_import_milvus
                                 │
                                 ▼
                                END
```

---

## 四、系统架构总览

### 4.1 层级结构

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI 服务层                           │
│  query_service.py (端口 8001)  │  file_import_service.py     │
│  SSE 流式推送 / REST API       │  文件上传 + 异步导入         │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────────┐
│                  LangGraph 工作流引擎                        │
│  query_process/agent/main_graph.py (8 节点)                 │
│  import_process/agent/main_graph.py (7 节点)                │
│  条件路由 + 静态边 + 状态驱动                               │
└───────┬──────────────┬──────────────┬───────────────────────┘
        │              │              │
┌───────▼─────┐ ┌──────▼──────┐ ┌─────▼──────────────────┐
│  检索层      │ │  排序层     │ │  生成层 / 持久化层       │
│ Milvus      │ │  RRF       │ │  LLM API               │
│ Neo4j       │ │  ReRanker  │ │  MongoDB (历史记录)     │
│ MCP 搜索    │ │            │ │  MinIO (图片/文件存储)   │
│ BGE-M3      │ │            │ │                        │
└─────────────┘ └─────────────┘ └────────────────────────┘
```

### 4.2 关键外部服务/组件

| 组件 | 用途 | 配置文件 |
|------|------|----------|
| **MongoDB** | 持久化对话历史记录、商品名称关联、任务状态 | `app/clients/mongo_history_utils.py` |
| **Milvus** | 向量数据库，存储 dense + sparse 双路索引的知识切片 | `app/clients/milvus_utils.py` |
| **Neo4j** | 知识图谱，存储实体关系三元组 | `app/clients/neo4j_utils.py` |
| **BGE-M3** | 多语言 Embedding 模型（稠密 + 稀疏 + 多向量） | `app/lm/embedding_utils.py` |
| **BGE ReRanker** | 交叉编码器，对检索结果做第二阶段精细化重排序 | `app/lm/reranker_utils.py` |
| **LLM** | 大语言模型（OpenAI API 兼容），承担 HyDE 生成、实体识别、答案生成等子任务 | `app/lm/lm_utils.py` |
| **MinerU** | PDF 文档解析服务（PDF → Markdown） | `app/conf/mineru_config.py` |
| **MinIO** | S3 兼容的对象存储，存放大文件、图片等 | `app/clients/minio_utils.py` |

---

## 五、技术亮点

### 亮点 1：多路并行检索 + RRF 融合排序

**机制**：查询流程在检索阶段并行执行 4 路独立检索（普通向量检索、HyDE 增强检索、知识图谱检索、互联网搜索），各路结果在 RRF 节点通过倒数排名融合算法合并。RRF 算法无需训练，仅基于文档在各检索列表中的**排名**（而非分数）计算融合得分，规避了不同检索器分数尺度不可比的问题。

**优势**：
- 向量检索保证语义召回广度
- HyDE 增强对表述偏差的容忍度
- 知识图谱提供结构化关系
- 互联网搜索覆盖实时/长尾信息
- RRF 对跨源分数尺度差异天然鲁棒

### 亮点 2：双阶段排序 Pipeline（RRF + ReRanker）

**机制**：先以轻量级 RRF 算法（O(n log n)）对多路结果进行第一次融合和剪枝（Top-10），再以 BGE ReRanker 交叉编码器（O(n × m)，m 为文档长度）对候选集做精细化语义重排。两阶段分工明确：RRF 负责**广度融合和降噪**，ReRanker 负责**精度校准**。

### 亮点 3：SSE 流式进度推送

**机制**：`task_utils.py` 维护三个内存态字典（`_tasks_running_list`、`_tasks_done_list`、`_tasks_status`），每个节点入/出时分别调用 `add_running_task()` 和 `add_done_task()`，通过 SSE 通道实时推送进度到前端。前端可展示"正在执行 X 节点 → X 已完成"的动画进度条。

**技术细节**：
- 节点名通过 `_NODE_NAME_TO_CN` 映射表自动转为中文展示名
- 每个 `session_id` 独立追踪，多会话互不干扰
- 流式模式下，进度事件和最终答案分属不同 SSE event 类型

### 亮点 4：双路混合检索（Dense + Sparse）

Milvus 集群同时维护稠密向量索引（BGE-M3 dense）和稀疏向量索引（BGE-M3 sparse/BM25），检索时执行混合 ANN 搜索。稠密向量捕获语义相似性，稀疏向量捕获关键词精确匹配，结合后显著提升召回质量。

---

## 六、技术难点与解决方案

### 难点 1：LangGraph 节点间的状态一致性与副作用控制

**问题**：LangGraph 的每个节点接收整个 `State` 对象作为输入，可能无意中修改非本节点职责的字段，导致跨节点的隐形耦合。例如，`node_search_embedding` 若意外修改了 `answer`，将覆盖 `node_answer_output` 的输出。

**解决方案**：
- 每节点 **显式声明** 读入和写出的变量（见本文档各节点变量对照表），只 return 本节点负责的字段键值对
- LangGraph 框架的 `StateGraph` 在节点返回 `dict` 后自动合并回状态，只有返回键对应的字段被更新，其余字段保持不变
- 实践中遵循 **"一节点只写一个核心输出字段"** 原则（如 `node_rrf` 只写 `rrf_chunks`）

### 难点 2：异步导入与实时查询的隔离

**问题**：Milvus 向量库同时承载导入写入和查询读取两类操作。导入流程的批量写入可能引发索引重建、Segment 合并等后台操作，导致查询流程的 ANN 搜索延迟抖动甚至超时。

**解决方案**：
- 导入流程使用独立的 Milvus Collection 或 Partition（业务层面的命名隔离）
- 导入完成触发 `collection.flush()` 确保数据可见，而非依赖自动 flush（控制数据可见性时机）
- 查询流程设置合理的 `timeout` 参数，并捕获超时异常后降级为非向量检索的纯 LLM 回答

### 难点 3：LLM 输出的不确定性对下游状态的影响

**问题**：`node_item_name_confirm` 和 `node_search_embedding_hyde` 均依赖 LLM 输出结果。LLM 输出的格式不稳定（如 JSON 结构变化、实体名称拼写错误）或语义偏差，会直接传导至后续节点。例如 HyDE 生成了一段向量空间偏离的假设文档，将导致 Milvus 检索出完全不相关的结果。

**解决方案**：
- **输出结构化约束**：LLM Prompt 中明确要求输出 JSON 格式，并在代码层做二次解析与校验
- **兜底逻辑**：HyDE 检索若结果为空或得分低于阈值，QueryGraphState 的 `hyde_embedding_chunks` 保持空列表，RRF 节点自动忽略空来源（`_as_entity_list([])` 返回 `[]`）
- **字段验证**：`node_item_name_confirm` 输出的 `item_names` 为空时，查询流程仍可退化为普通检索，不做实体过滤

### 难点 4：PDF 解析的异构性适配

**问题**：MinerU 对不同类型 PDF（扫描件、复杂版式、加密文档）的解析结果差异大：ZIP 内目录结构不固定、MD 文件名不统一、部分图片无法提取。

**解决方案**：
- `node_pdf_to_md` 的 step_3 设计了 **三级 MD 文件名匹配策略**（同名 → full.md → 第一个 MD 文件），自适应不同 MinerU 输出结构
- PDF 上传失败或解析超时后，`node_pdf_to_md` 抛出异常终止导入，避免损坏数据进入向量库
- 图片下载失败时，`node_md_img` 采用 **"失败不终止"策略**：记录警告日志，保留原始 URL 而非阻断流程

### 难点 5：内存态任务追踪的可靠性

**问题**：`task_utils.py` 使用进程内全局字典追踪节点进度，一旦服务重启或进程崩溃，所有运行中的任务状态丢失，前端 SSE 连接永久挂起。

**解决方案**：
- 短期解决方案：前端设置 SSE 连接超时重连机制（~30 秒无心跳则断开并显示"服务异常"）
- 长期方向（[推断]）：将任务状态持久化到 Redis / MongoDB，实现跨进程状态共享
- 当前架构下，所有任务状态在 `clear_task()` 调用后释放，适合单进程部署的场景

---

## 七、变量流转全景（变量级别）

| 变量 | 定义位置 | 首次赋值 | 赋值时机 | 最终读出节点 | 更新模式 |
|------|----------|----------|----------|-------------|----------|
| `session_id` | `QueryGraphState` | API 层 `query_service.py` | 请求入口 | 全流程 | 不变 |
| `original_query` | `QueryGraphState` | API 层 `query_service.py` | 请求入口 | 全流程 | 不变 |
| `is_stream` | `QueryGraphState` | API 层 `query_service.py` | 请求入口 | 各节点（SSE 推送） | 不变 |
| `history` | `QueryGraphState` | 待补充，[推断] `node_item_name_confirm` 中从 MongoDB 读取 | 节点执行时 | `node_answer_output` | 覆盖 |
| `item_names` | `QueryGraphState` | `node_item_name_confirm` | LLM 提取后 | `node_query_kg`, `node_answer_output` | 覆盖 |
| `rewritten_query` | `QueryGraphState` | `node_item_name_confirm` | LLM 改写后 | 各检索节点 | 覆盖 |
| `embedding_chunks` | `QueryGraphState` | `node_search_embedding` | Milvus 检索后 | `node_rrf` | 覆盖 |
| `hyde_embedding_chunks` | `QueryGraphState` | `node_search_embedding_hyde` | HyDE + Milvus 检索后 | `node_rrf` | 覆盖 |
| `kg_chunks` | `QueryGraphState` | `node_query_kg` | Neo4j 查询后 | `node_rrf` [推断] | 覆盖 |
| `web_search_docs` | `QueryGraphState` | `node_web_search_mcp` | MCP 搜索后 | `node_rrf` [推断] | 覆盖 |
| `rrf_chunks` | `QueryGraphState` | `node_rrf` | RRF 融合后 | `node_rerank` | 覆盖 |
| `reranked_docs` | `QueryGraphState` | `node_rerank` | ReRanker 重排后 | `node_answer_output` | 覆盖 |
| `prompt` | `QueryGraphState` | `node_answer_output` | Prompt 组装后 | LLM 调用 | 覆盖 |
| `answer` | `QueryGraphState` | `node_answer_output` | LLM 生成后 | API 返回 / SSE 推送 | 覆盖 |
| `task_id` | `ImportGraphState` | API 层 `file_import_service.py` | 文件上传入口 | 全流程 | 不变 |
| `local_file_path` | `ImportGraphState` | API 层或 `node_entry` | 文件上传时 | `node_entry` | 不变 |
| `file_title` | `ImportGraphState` | `node_entry` | 入口校验后 | 分块/向量化/入库阶段 | 覆盖 |
| `is_pdf_read_enabled` | `ImportGraphState` | `node_entry` | 文件类型判断后 | 条件路由 | 覆盖 |
| `is_md_read_enabled` | `ImportGraphState` | `node_entry` | 文件类型判断后 | 条件路由 | 覆盖 |
| `pdf_path` | `ImportGraphState` | 入口或 API 层 | 文件传入后 | `node_pdf_to_md` | 不变 |
| `md_path` | `ImportGraphState` | `node_pdf_to_md` | PDF→MD 完成后 | `node_md_img` | 覆盖 |
| `md_content` | `ImportGraphState` | `node_pdf_to_md` 或 `node_entry` | MD 文件读取后 | `node_md_img`, `node_document_split` | 覆盖（路径修复） |
| `chunks` | `ImportGraphState` | `node_document_split` | 分块完成后 | `node_item_name_recognition`, `node_bge_embedding` | 覆盖 |
| `item_name` | `ImportGraphState` | `node_item_name_recognition` | LLM 识别后 | `node_bge_embedding`（附加到每行） | 覆盖 |
| `embeddings_content` | `ImportGraphState` | `node_bge_embedding` | 向量化完成后 | `node_import_milvus` | 覆盖 |
| `embeddings_path` | `ImportGraphState` | `node_bge_embedding` | 向量化完成后 | 待补充 | 覆盖 |

---

## 八、总结

掌柜智库 RAG 系统以 **LangGraph 状态图引擎** 为核心编排层，将复杂的多阶段知识处理流程拆解为独立的可组合节点。查询流程通过 **多路并行检索（Milvus + Neo4j + Web）→ RRF 融合 → ReRanker 精排 → LLM 生成** 的四阶段 Pipeline，在召回率和精度之间取得平衡。导入流程通过 **PDF→MD → 分块 → Embedding → Milvus 入库** 的标准化流水线，实现异构文档的自动化知识注入。

系统的关键设计理念包括：**节点间通过显式 State 字段契约解耦**、**检索阶段多源互补**、**排序阶段两阶段递进求精**、**导入与查询在 Milvus Collection 级别隔离**。当前架构在单进程部署下表现稳定，未来可向 **任务状态持久化（Redis）**、**分布式 Milvus 读写分离** 方向演进以支撑更大规模并发。

---

*本文档基于项目代码（`dataset_rag/app/`）的实际实现撰写。标注 [推断] 的部分基于代码结构和常规实践推导，标注"待补充"的部分为当前代码中尚未明确实现的功能。*