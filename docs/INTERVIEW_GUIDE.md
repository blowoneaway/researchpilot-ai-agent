# ResearchPilot 面试学习手册

这份手册的目标不是背框架名称，而是让你能解释每个组件为什么存在。

## 一分钟介绍

ResearchPilot 接收机器学习实验 CSV 和研究文档。LangGraph Router 判断问题属于 CSV 分析、RAG 检索或联合证据；CSV Agent 调用真实分析工具，RAG 使用本地 BGE 与 Chroma 检索文档，最后由 DeepSeek 基于证据生成回答。FastAPI 提供接口，SSE 展示执行进度，SQLite 保存会话，评估集持续检查 Agent 质量。

## Agent 与普通聊天的区别

普通聊天只有“问题 → 模型 → 文本”。Agent 是“问题 → 判断下一步 → 调用工具 → 观察结果 → 继续或结束”。本项目的工具结果来自 Pandas 计算，因此模型不能随意编造最高准确率。

## LangGraph 三个概念

- **State**：整个任务共享的数据，例如问题、文件 ID、路由、来源和最终回答。
- **Node**：一个处理步骤，例如 Router 或 Retriever。
- **Conditional Edge**：根据路由结果选择下一节点。

使用它的原因是让多步骤流程显式、可测试，后续容易增加重试、人工确认和 Checkpoint。

## RAG 五步

1. Loader 读取 PDF/TXT/Markdown。
2. Splitter 把长文档切成 chunk。
3. BGE 把 chunk 转成 512 维向量。
4. Chroma 保存向量和来源信息。
5. 用户问题也转成向量，检索 Top-K 相似 chunk。

Chunk 太大会混入无关内容；太小会破坏上下文。Overlap 用少量重复避免一句话刚好被切断。Top-K 太小可能漏证据，太大则增加噪声。

## 为什么 DeepSeek 和 Embedding 分开

DeepSeek 擅长理解、路由、Tool Calling 和生成；BGE 专门负责向量检索。解耦后不依赖聊天服务提供 Embedding，成本也更低。

## 为什么同时需要 SQLite 和 Chroma

- SQLite 保存结构化业务记录：会话、消息、文件名、索引状态。
- Chroma 保存向量：文档片段以及它们的语义位置。

面试回答：“SQLite 管业务关系，Chroma 管语义检索。”

## 为什么要 SSE 和后台索引

模型调用和文档索引都可能较慢。后台索引让上传接口快速返回任务 ID；SSE 让浏览器持续收到路由和工具进度。这改善用户体验，也避免长请求看起来像卡死。

## 测试与评估的区别

- Pytest：代码是否按约定工作，例如 404、数据库保存和 SSE 格式。
- Agent Evaluation：模型行为是否正确，例如选对路由和工具、回答关键事实、返回引用。

不能只说“看起来回答不错”，因为这种判断不可重复。评估集让模型或 Prompt 修改前后可以比较。

## CI、Docker 和部署

- Docker 保证运行环境一致。
- GitHub Actions 在每次提交后自动测试和构建，防止坏代码进入主分支。
- Render 把 Docker 服务放到公网并周期性请求 `/health` 判断服务是否正常。

## 建议演示顺序

1. 上传 CSV，询问最佳模型，展示 CSV 路由与工具。
2. 上传评估知识文档，询问 F1，展示后台索引、RAG 路由和来源。
3. 同时选择 CSV 与知识库，提出联合问题，展示 BOTH 路径。
4. 打开评估 JSON，解释 Route/Tool/Keyword/Citation/Hit@K。
5. 打开 GitHub Actions，展示自动测试和 Docker 构建记录。

## 不要夸大的地方

这是可靠的作品集 MVP，不是生产级多租户平台。目前没有鉴权、混合检索、Reranker、分布式任务和生产监控。能够清楚说明边界，通常比声称“已经生产级”更可信。
