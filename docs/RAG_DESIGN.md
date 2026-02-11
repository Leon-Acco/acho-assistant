# RAG 详细设计文档

## 1. 目标与边界

### 1.1 目标

- 构建一个个人私密知识助手，优先回答“我自己的文档/网页”内容。
- 支持多模型切换，默认 `DeepSeek Chat`。
- 保证可解释性：每次回答都附带引用片段。
- 在可控成本下提高中文检索质量。

### 1.2 非目标

- 不做全网搜索引擎。
- 不做企业级多租户权限系统（当前是单用户场景）。
- 不在第一阶段处理复杂工作流（Agent 工具编排、函数调用链路）。

## 2. 总体架构

```text
[文件/URL输入]
      |
      v
[解析与清洗] -> [切块 Chunking] -> [索引存储]
                                  |----> BM25/FTS (关键词)
                                  |----> Vector DB (Embedding)

用户问题 -> [Query改写/扩展] -> [Hybrid召回] -> [Rerank] -> [上下文组装]
                                                       |
                                                       v
                                                  [LLM生成]
                                                       |
                                                       v
                                                [回答 + 引用]
```

当前代码已经实现：
- 文件/URL 导入
- SQLite + FTS 检索
- 基础 RAG 问答
- 模型切换（DeepSeek/OpenAI/Ollama）

下一阶段建议升级为 `Hybrid RAG`：关键词检索 + 向量检索 + 重排。

## 3. 数据选择策略（Data Selection）

### 3.1 数据分层

建议把个人知识按敏感性分层：

1. `L0-公开`：公开网页、无敏感信息资料。
2. `L1-内部`：工作笔记、学习笔记、计划草稿。
3. `L2-敏感`：账号、密钥、证件、财务明细。

### 3.2 入库原则

- `必要性`: 仅导入会被问到的内容。
- `最小化`: 同一信息不重复导入多个版本。
- `时效性`: 高频变化的数据要有更新时间元数据。
- `可追溯`: 每条 chunk 需保留来源、时间、版本。

### 3.3 清洗规则

- 去除网页噪声：导航栏、脚本、样式、版权块。
- 合并连续空白与换行，保留段落语义。
- 对高敏字段可做脱敏入库（如手机号中间位掩码）。

## 4. Chunking 设计

### 4.1 建议参数

- 通用文档：`chunk_size=600~1000` 字符，`overlap=80~150`。
- FAQ/短条目：可降低到 `200~400`。
- 长教程/规范：可提高到 `1200`，并加标题感知分块。

### 4.2 分块策略优先级

1. 标题/小节优先切分。
2. 其次按段落切分。
3. 最后按长度兜底切分。

### 4.3 元数据字段

每个 chunk 至少带：
- `document_id`
- `chunk_index`
- `source_type` (`file`/`url`)
- `source`
- `title`
- `created_at`
- `sensitivity_level`（可选）
- `tags`（可选）

## 5. Embedding 选型建议

## 5.1 选型维度

- 中文语义检索效果
- 多语言支持
- 本地可部署性
- 向量维度与存储成本
- API 成本与稳定性

### 5.2 推荐方案

#### 方案 A（云端优先）

- Embedding: `text-embedding-3-large` 或同级模型
- 优点: 语义效果稳定，接入简单
- 缺点: 成本与隐私依赖云端

#### 方案 B（本地优先）

- Embedding: `bge-m3` / `bge-large-zh`（本地推理）
- 优点: 隐私更强，可离线
- 缺点: 需要本地算力与运维

#### 方案 C（折中）

- L0/L1 使用云端 embedding，L2 使用本地 embedding
- 优点: 成本/效果/隐私平衡
- 缺点: 系统复杂度上升

### 5.3 你的场景建议

你是个人私密知识库，建议优先：
- 默认走本地 embedding（L2 数据）
- 非敏感数据可选云 embedding
- 强制保留关键词检索兜底（防止向量误召回）

## 6. 检索策略（RAG 核心）

### 6.1 Hybrid Retrieval

建议采用三阶段：

1. `召回`: BM25/FTS + Vector TopK 并行召回。
2. `融合`: RRF（Reciprocal Rank Fusion）或加权融合。
3. `重排`: Cross-Encoder 或 LLM Rerank，取最终 TopN。

### 6.2 评分融合（示例）

```text
final_score = 0.35 * bm25_norm + 0.45 * vector_norm + 0.20 * rerank_score
```

这只是初值，需按你的问答日志调参。

### 6.3 上下文组装规则

- 只选最终 TopN（如 4~8）片段。
- 总上下文长度限制（如 6k~12k 字符）。
- 同文档相邻 chunk 可合并，减少碎片化。
- 强制输出引用编号 `[1][2]`。

## 7. LangChain 实现流程（参考）

下面给出建议的工程流程代码（可作为下一阶段改造模板）。

### 7.1 依赖建议

```bash
pip install langchain langchain-openai langchain-community \
            langchain-text-splitters langchain-qdrant qdrant-client
```

### 7.2 入库流程代码（Ingestion）

```python
from langchain_community.document_loaders import TextLoader, PyPDFLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient


def load_documents(file_paths: list[str], urls: list[str]):
    docs = []
    for path in file_paths:
        if path.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())
        else:
            docs.extend(TextLoader(path, encoding="utf-8").load())

    for url in urls:
        docs.extend(WebBaseLoader(url).load())

    return docs


def build_chunks(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    return splitter.split_documents(docs)


def build_vector_store(chunks):
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large",
        # base_url/api_key 可切到 DeepSeek 兼容服务或本地 embedding 服务
    )

    client = QdrantClient(path="./data/qdrant")

    return QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=client,
        collection_name="personal_kb",
    )
```

### 7.3 查询流程代码（Retrieval + Generation）

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def ask_question(vector_store, question: str):
    retriever = vector_store.as_retriever(search_kwargs={"k": 6})
    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(
        [f"[{idx+1}] {doc.page_content}" for idx, doc in enumerate(retrieved_docs)]
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是私密知识助理。仅基于上下文回答；若证据不足就明确说不知道；回答末尾加引用编号。",
        ),
        ("human", "问题:\n{question}\n\n上下文:\n{context}"),
    ])

    llm = ChatOpenAI(
        model="deepseek-chat",
        base_url="https://api.deepseek.com/v1",
        api_key="YOUR_DEEPSEEK_KEY",
        temperature=0.2,
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"question": question, "context": context})

    return {
        "answer": answer,
        "sources": [doc.metadata for doc in retrieved_docs],
    }
```

### 7.4 在 LangChain 中做 Hybrid + Rerank

可在召回层扩展：
- `BM25Retriever`（关键词）
- `VectorStoreRetriever`（向量）
- `EnsembleRetriever`（融合）
- `CrossEncoderReranker`（重排）

## 8. 数据库与索引建议

### 8.1 推荐存储组合

- 元数据/权限/审计：`SQLite/PostgreSQL`
- 向量索引：`Qdrant`（本地 path 模式即可）
- 关键词检索：`SQLite FTS5`（保留兜底）

### 8.2 删除一致性

- 删除文档时，必须同步删除：
  - 元数据记录
  - chunk 记录
  - FTS 索引
  - Vector DB points

## 9. 质量评估与迭代

### 9.1 离线评估集

建议手工构建 100~300 条问答集，覆盖：
- 事实问答
- 多跳关联
- 时间敏感
- 否定/反问
- 无答案场景

### 9.2 核心指标

- `Recall@K`：正确片段是否被召回
- `MRR`：正确片段排名质量
- `Faithfulness`：回答是否有依据
- `Citation Precision`：引用是否匹配内容
- `No-Answer Precision`：该拒答时是否正确拒答

### 9.3 在线观测

- 每次查询记录：检索命中、上下文长度、模型耗时、失败率。
- 每次回答记录：用户反馈（有用/无用）+ 纠错结果。

## 10. 安全与隐私

- 默认只监听 `127.0.0.1`。
- 建议新增 Web 登录口令或本地系统账户鉴权。
- 对 L2 数据启用字段级脱敏与导入审批。
- API Key 仅放 `.env`，禁止入库。
- 输出审查：防止模型把无关敏感片段拼接泄露。

## 11. 分阶段落地路线

### Phase 1（已完成）

- 文档/URL 导入
- SQLite FTS 检索
- 基础问答 + 引用
- 页面模型切换（默认 DeepSeek）

### Phase 2（建议下一步）

- 加入向量索引（Qdrant）
- 引入 Embedding（本地或云）
- Hybrid 检索 + Rerank

### Phase 3

- 用户反馈闭环与自动评估
- 权限/分级存储
- 任务化 agent（提醒、总结、自动更新）

## 12. 与当前代码的对应关系

- 模型切换入口：`/api/models` + 前端下拉框
- 问答接口：`/api/chat`（支持 `model_id`）
- 数据检索：`app/db.py`（FTS + LIKE 兜底）
- 文档解析：`app/ingest.py`
- 模型路由：`app/llm.py`
- LangChain 混合检索链路：`app/rag_chain.py`

这份文档可作为下一步把当前实现升级到完整 Hybrid RAG 的执行蓝图。

## 13. 已落地实现（v0.3）

当前版本已经把离线/在线双链路接入主流程：

1. `offline`：基于本地知识库构建 BM25 离线索引
2. `online`：用户问题结合最近会话历史进行查询扩展
3. 多查询召回后执行 RRF 候选融合
4. 使用 LangChain BM25Retriever 对融合结果重排
5. `hybrid`：融合 offline 与 online 候选，再送入 LLM

接口会返回：
- `retrieval.engine`: 当前检索引擎标识
- `retrieval.queries`: 查询扩展后的检索词列表
- `retrieval.mode`: 当前使用链路（`offline` / `online` / `hybrid`）
