# Acho Assistant - 私密知识库 Web 助手

本项目是一个本地优先的个人知识库助手，支持：
- 文件/网页导入（`txt / md / pdf / url`）
- Gemini 风格会话交互（中心化聊天 + 底部浮动输入区）
- 模型可切换（默认 `DeepSeek Chat`）
- RAG 双链路：`offline` + `online` + `hybrid`
- 会话记忆（带 `session_id`）
- 聊天历史列表与会话恢复
- 一键将会话记录入库（作为 `chat_session` 文档参与检索）

## 1. 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

至少配置：

```env
DEEPSEEK_API_KEY=your_key
```

启动：

```bash
python -m app.main
```

浏览器打开：`http://127.0.0.1:8000`

## 2. 模型与检索模式

前端支持两类选择：
- `模型`：DeepSeek/OpenAI/Ollama/仅检索
- `链路`：
  - `Hybrid`：离线索引 + 在线查询融合（默认）
  - `Offline`：仅离线索引链路
  - `Online`：仅在线查询链路（带会话上下文）

## 3. RAG 链路说明

### Offline 链路
- 从本地知识库构建全文离线索引（BM25）
- 适合稳定、低延迟、离线可用的检索

### Online 链路
- 基于当前问题 + 最近会话历史做查询扩展
- 多查询召回并融合，提升跟进问题命中率

### Hybrid 链路
- Offline 与 Online 的候选融合
- RRF + BM25 重排，兼顾稳定性和准确率

## 4. API 概览

- `GET /api/health` 服务状态（含离线索引状态）
- `GET /api/models` 模型列表
- `GET /api/retrieval/status` 离线检索状态
- `POST /api/retrieval/rebuild` 手动重建离线索引
- `POST /api/import/files` 上传文件
- `POST /api/import/url` 导入网页
- `GET /api/documents` 文档列表
- `DELETE /api/documents/{id}` 删除文档
- `POST /api/chat` 问答
- `GET /api/history/sessions` 会话列表
- `GET /api/history/sessions/{session_id}` 会话消息
- `POST /api/history/sessions/{session_id}/ingest` 会话转知识库文档

`POST /api/chat` 关键参数：
- `question`
- `model_id`
- `session_id`
- `retrieval_mode`（`hybrid` / `offline` / `online`）
- `top_k`

## 5. 如何验证“查询记录已入知识库”

1. 在页面聊天区先发起几轮对话。
2. 左侧“聊天记录”点击“刷新”，确认出现对应会话。
3. 选中该会话后点击“将当前会话入库”。
4. 成功后会看到状态提示：`会话已入库: 文档#...，切块 ...`。
5. 在“知识库”列表点击“刷新”，确认新增一条 `source_type=chat_session` 且 `source=<session_id>` 的文档。
6. 再提一个只在该会话提到的关键词问题，查看“引用片段”是否引用到该 `chat_session` 文档。

## 6. 隐私建议

- 默认仅监听本机 `127.0.0.1`
- 数据保存在本地 `SQLite`（`./data/kb.db`）
- 使用云模型时，问题与检索片段会发送到对应模型服务
- 高敏信息建议脱敏后再入库

## 7. 设计文档

详细设计见：`docs/RAG_DESIGN.md`
