# ResearchPilot AI Agent

一个面向机器学习实验分析的全栈 AI Agent。用户可以上传实验 CSV 和研究文档，通过自然语言触发数据分析工具或 RAG 检索，获得带工具轨迹、图表、报告与来源引用的回答。会话和知识库元数据会持久化保存。

## 项目亮点

- **Agent 工具调用**：基于 OpenAI-compatible Function Calling，自主选择 CSV 读取、Schema 识别、模型比较、训练异常检测、图表和报告工具。
- **LangChain RAG**：使用 LangChain Loader、RecursiveCharacterTextSplitter、OpenAI Embeddings 与 Chroma，支持 PDF、TXT、Markdown 知识库。
- **可解释执行**：API 和前端展示 `tool_trace`、RAG 来源、生成图表与 Markdown 报告。
- **数据持久化**：SQLite 保存会话、消息和知识库元数据；Chroma 持久化向量索引。
- **完整前端**：提供数据上传、知识库上传、对话、历史会话、引用与结果展示页面。
- **工程化**：FastAPI、Docker Compose、环境变量配置与 Pytest 自动化测试。

## 系统架构

```text
Browser UI
   │
FastAPI API ── SQLite (conversations / messages / knowledge metadata)
   │
   ├── ResearchPilot Tool-calling Agent
   │      ├── CSV / schema / statistics
   │      ├── chart / issue detection
   │      └── Markdown report
   │
   └── LangChain RAG ── Chroma Vector Store
          ├── PDF / TXT / Markdown loader
          ├── text splitter
          └── OpenAI-compatible embeddings
```

## 快速启动

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

在 `backend/.env` 中配置兼容 OpenAI API 的模型与 Embedding 服务：

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

启动：

```powershell
cd backend
uvicorn app:app --reload
```

- 前端工作台：<http://127.0.0.1:8000>
- Swagger：<http://127.0.0.1:8000/docs>

也可以使用 Docker：

```powershell
docker compose up --build
```

## 演示流程

1. 新建研究对话。
2. 上传 `backend/examples/experiment_results.csv`。
3. 询问“比较所有模型，检测训练异常并生成图表和报告”。
4. 上传 PDF/TXT/Markdown 研究资料作为知识库。
5. 选择知识库后提问，查看回答中的引用文件、页码与 Agent 工具轨迹。
6. 刷新页面后从历史会话恢复结果。

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | 服务健康检查 |
| POST | `/api/upload` | 上传实验 CSV |
| POST | `/api/knowledge` | 上传并索引知识文档 |
| GET | `/api/knowledge` | 知识文档列表 |
| POST | `/api/conversations` | 创建会话 |
| GET | `/api/conversations` | 会话列表 |
| GET | `/api/conversations/{id}` | 会话和消息历史 |
| POST | `/api/chat` | Agent / RAG 问答 |

## 测试

```powershell
cd backend
python -m pytest -q
```

测试覆盖健康检查、上传、Agent API、工具执行、Schema 检测、统计分析、会话和知识库元数据持久化。

## 简历描述

设计并实现 ResearchPilot 全栈 AI 研究 Agent：基于 FastAPI 与 OpenAI-compatible Tool Calling 编排 CSV 分析、模型对比、训练异常检测、图表及报告生成工具；使用 LangChain、Chroma 和 Embeddings 构建支持 PDF/TXT/Markdown 的 RAG 知识库，并通过 SQLite 持久化会话与消息；实现可展示工具轨迹、来源引用和分析产物的响应式 Web 工作台，配套 Docker Compose 与 Pytest 自动化测试。

## 后续演进

- SSE 流式响应与任务进度
- PostgreSQL + pgvector 与 Alembic
- 用户认证、知识库权限和对象存储
- LangGraph Planner / Reflection 工作流
- RAG 检索质量评估与 Agent 可观测性
