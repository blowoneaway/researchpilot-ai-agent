# ResearchPilot · Agentic RAG 实验研究助手

[![CI](https://github.com/blowoneaway/researchpilot-ai-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/blowoneaway/researchpilot-ai-agent/actions/workflows/ci.yml)

ResearchPilot 是一个面向机器学习实验分析的全栈 AI Agent。用户可以上传实验 CSV 与 PDF/TXT/Markdown 文档，LangGraph 会判断问题需要数据分析、知识检索，还是联合两类证据，再生成带工具轨迹、来源、图表和报告的回答。

![ResearchPilot demo](docs/demo.gif)

## 为什么做这个项目

普通聊天机器人只能“问一句、答一句”。ResearchPilot 希望完成一条可以验证的工作闭环：

```text
上传数据或文档 → Agent 判断任务 → 调用工具/检索证据
→ 生成结论 → 展示执行过程 → 保存会话 → 自动评估质量
```

## 系统工作流

```mermaid
flowchart LR
    U[用户问题] --> R{LangGraph Router}
    R -->|csv| C[CSV Tool-calling Agent]
    R -->|rag| K[LangChain RAG Retriever]
    R -->|both| C
    C -->|both| K
    C --> S[Evidence Synthesizer]
    K --> S
    S --> A[回答 / 引用 / 图表 / 报告]
```

前端使用 SSE 显示 Router、工具调用、检索和生成进度。知识文档上传后在后台建立向量索引，前端通过状态接口查询进度。

## 技术选择：它们是什么，为什么使用

### AI Agent

Agent 可以理解为“会根据目标决定下一步动作的大模型程序”。它不只生成文字，还能选择并调用代码工具。本项目的 CSV Agent 可以选择字段识别、模型比较、异常检测、画图和报告工具。

### Tool Calling

Tool Calling 是让大模型输出结构化的“调用哪个函数、传什么参数”，后端执行真实 Python 函数后再把结果交给模型。它让回答能够基于真实 CSV 计算，而不是让模型猜数字。

### LangGraph

LangGraph 是管理 Agent 多步骤流程的状态图框架。这里用它把任务拆成 Router、CSV Agent、RAG Retriever、Synthesizer 四个节点。相比一个很长的 `if/while`，状态图更容易增加分支、重试、人工审批和执行记录。

### RAG

RAG 是“先检索资料，再让模型回答”。模型不需要记住用户上传的文档，而是先找到相关段落，把这些证据连同问题一起交给 DeepSeek，从而减少脱离资料的回答。

### Embedding 与 BGE

Embedding 把文本转换成一组数字向量；语义相近的文本，向量距离通常更近。本项目使用本地 `BAAI/bge-small-zh-v1.5`，所以向量化不需要额外 API Key，DeepSeek 只负责推理和生成。

### Chroma

Chroma 是向量数据库，保存文档片段和 Embedding。用户提问时，它负责找出语义最相近的片段。简单说：Chroma 管“知识怎么被语义搜索”。

### SQLite

SQLite 是关系型业务数据库，保存会话、消息、文件名和索引状态。简单说：SQLite 管“用户做过什么”，Chroma 管“文档内容和问题是否相似”。

### SSE

SSE 是服务器持续向浏览器发送事件的协议。AI 任务可能需要等待数秒，SSE 让页面依次显示“已选择 RAG 路径”“正在检索”“正在生成”，避免用户面对没有反馈的空白页面。

### Pytest 与评估集

Pytest 检查代码行为是否被改坏；评估集检查 AI 行为是否符合预期。项目包含 24 条 CSV/RAG/联合问题，分别统计路由、工具、关键事实和引用指标。两者区别是：测试关注软件正确性，评估关注 AI 输出质量。

### Docker

Docker 把 Python、依赖和项目代码打包成统一运行环境，减少“我的电脑能跑，服务器不能跑”的差异。

### GitHub Actions（CI）

CI 是持续集成。每次推送 GitHub 后，云端会自动运行 25 项测试、检查前端 JavaScript，并尝试构建 Docker 镜像。绿色通过标记说明提交在干净环境里也能构建。

### Render

Render 是云部署平台。仓库中的 `render.yaml` 描述如何根据 Dockerfile 启动服务、配置 DeepSeek 环境变量和调用 `/health` 健康检查。

## 核心代码

- `backend/workflow.py`：LangGraph 状态、节点、条件边和 SSE 事件。
- `backend/agent.py`：CSV Tool Calling 循环。
- `backend/knowledge_base.py`：文档加载、切片、Embedding 和 Chroma 检索。
- `backend/database.py`：SQLite 会话和知识库状态。
- `backend/evaluation/`：24 条评估数据和评估脚本。
- `frontend/`：上传、知识库选择、流式进度和结果页面。
- `.github/workflows/ci.yml`：自动测试与 Docker 构建。

## 本地启动

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

配置 `backend/.env`：

```env
CHAT_API_KEY=your_deepseek_key
CHAT_BASE_URL=https://api.deepseek.com
CHAT_MODEL=deepseek-v4-flash

EMBEDDING_PROVIDER=local
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
```

启动：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload
```

- 工作台：<http://127.0.0.1:8000>
- Swagger API 文档：<http://127.0.0.1:8000/docs>

## 测试与评估

```powershell
# 软件回归测试
.\.venv\Scripts\python.exe -m pytest -q

# 完整 Agent/RAG 评估，会调用聊天模型
.\.venv\Scripts\python.exe evaluation\run_evaluation.py

# 只测试本地检索，不调用聊天模型
.\.venv\Scripts\python.exe evaluation\run_evaluation.py --retrieval-only
```

评估报告输出到 `backend/outputs/`，包含：

- Route Accuracy：LangGraph 是否选对 CSV/RAG/BOTH 路径。
- Tool Selection：Agent 是否调用预期工具。
- Answer Keywords：回答是否包含关键事实。
- Citation Presence：需要文档证据时是否返回来源。
- Hit@K：正确证据是否进入前 K 条检索结果。

当前基线（2026-07-18，DeepSeek + 本地 BGE）：

| 指标 | 结果 |
|---|---:|
| 完整评估通过率 | 24/24（100%） |
| Route Accuracy | 100% |
| Tool Selection | 100% |
| Answer Keywords | 100% |
| Citation Presence | 100% |
| 本地 Retrieval Hit@K | 8/8（100%） |

该结果只代表当前 24 条固定评估集，不代表所有真实问题都能达到 100%。

## 在线部署

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/blowoneaway/researchpilot-ai-agent)

点击按钮后登录 Render，并在 `CHAT_API_KEY` 中填写 DeepSeek Key。免费实例的文件系统是临时的，重新部署后上传记录可能消失；它适合简历 Demo，不适合作为生产数据存储。

## API

| Method | Path | 作用 |
|---|---|---|
| GET | `/health` | 云平台健康检查 |
| POST | `/api/upload` | 上传实验 CSV |
| POST | `/api/knowledge` | 创建后台文档索引任务 |
| GET | `/api/knowledge/{id}` | 查询索引进度 |
| POST | `/api/chat` | 普通 Agent 请求 |
| POST | `/api/chat/stream` | SSE 流式 Agent 事件 |
| GET/POST | `/api/conversations` | 会话历史 |

## 简历描述

设计并实现 ResearchPilot 全栈 Agentic RAG 研究助手：使用 LangGraph 构建 Router、CSV Tool-calling Agent、RAG Retriever 和 Evidence Synthesizer 状态工作流；基于 LangChain、FastEmbed/BGE 与 Chroma 完成文档加载、切片、向量检索和来源引用；通过 FastAPI SSE 展示 Agent 执行进度，使用后台任务处理文档索引，并以 SQLite 持久化会话和任务状态；构建 24 条覆盖路由、工具、关键事实和引用的评估集、25 项 Pytest 测试，以及 GitHub Actions/Docker/Render 部署链路。

## 当前边界

- Router 还没有置信度阈值、重试和人工审批。
- RAG 目前是稠密向量检索，尚未加入 BM25 混合检索和 Reranker。
- SQLite/Chroma 适合单机 Demo；多用户生产环境应迁移 PostgreSQL/pgvector。
- Render 免费实例使用临时磁盘，持久化部署需要付费磁盘或外部数据库/对象存储。
- 暂未实现登录、租户隔离、限流和完整可观测性。
