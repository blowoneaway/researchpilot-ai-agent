# ResearchPilot

ResearchPilot is a FastAPI-based AI research experiment agent. Upload a machine-learning experiment CSV, ask a question in natural language, and receive an evidence-based answer with transparent tool traces, generated charts, and an optional Markdown report.

ResearchPilot 是一个基于 FastAPI 和 OpenAI-compatible Tool Calling 的科研实验分析 Agent。它可以读取机器学习实验 CSV，通过自然语言问题自动完成字段识别、模型比较、训练问题检测、图表生成和 Markdown 报告生成。

## Highlights

- OpenAI-compatible Tool Calling，支持 OpenAI、DeepSeek 等兼容服务
- 返回完整 `tool_trace`，便于观察 Agent 的工具选择和执行结果
- 自动识别 model、accuracy、F1、loss、epoch、lr 和 batch size 字段
- 比较模型指标并选出表现最佳的模型
- 生成指标对比图和训练曲线
- 检测 loss oscillation、loss increase 和可能的训练不稳定
- 生成可分享的 Markdown 实验报告
- 支持本地运行与 Docker Compose 部署

## Demo Result

使用仓库中的 `backend/examples/experiment_results.csv` 进行完整分析时，ResearchPilot 会识别 9 条实验记录，并根据最高 accuracy 选出 `roberta-base`：

- Best accuracy: `0.889`
- Best F1: `0.883`
- Lowest loss: `0.329`
- Generated charts: `2`
- Generated report: `1`

### Model Metric Comparison

![Model metric comparison](docs/images/metric_comparison.png)

### Training Curve

![Training curve](docs/images/training_curve.png)

## Agent Workflow

```mermaid
flowchart TD
    A[Upload experiment CSV] --> B[FastAPI Backend]
    B --> C[LLM Agent]
    C --> D{Tool Calling}
    D --> E[Read CSV]
    D --> F[Inspect Schema]
    D --> G[Compare Models]
    D --> H[Generate Charts]
    D --> I[Detect Training Issues]
    D --> J[Generate Report]
    E --> K[Tool Trace]
    F --> K
    G --> K
    H --> K
    I --> K
    J --> K
    K --> L[Answer + Charts + Report]
```

## Tech Stack

- Python 3.11+
- FastAPI and Uvicorn
- Pandas and Matplotlib
- OpenAI Python SDK
- Pydantic
- Pytest
- Docker Compose

## Project Structure

```text
researchpilot-ai-agent/
|-- backend/
|   |-- app.py                 # FastAPI endpoints
|   |-- agent.py               # Tool-calling Agent loop
|   |-- tools/                 # Analysis and generation tools
|   |-- tests/                 # Automated tests
|   |-- examples/              # Example experiment CSV
|   |-- uploads/               # Runtime uploads
|   |-- outputs/               # Generated charts and reports
|   |-- .env.example
|   |-- Dockerfile
|   `-- requirements.txt
|-- docs/images/               # README demo images
|-- docker-compose.yml
`-- README.md
```

## Local Setup

Run the following commands from the project root:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Configure `backend/.env`:

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini
```

For DeepSeek:

```env
OPENAI_BASE_URL=https://api.deepseek.com
MODEL_NAME=deepseek-chat
```

`backend/.env` is loaded automatically when the Agent starts. Existing process-level environment variables take precedence over values in the file.

Start the API from the `backend` directory:

```powershell
uvicorn app:app --reload
```

Open the interactive Swagger documentation at <http://127.0.0.1:8000/docs>.

## Docker

Run from the project root:

```powershell
docker compose up --build
```

The API will be available at <http://127.0.0.1:8000> and the Swagger documentation at <http://127.0.0.1:8000/docs>.

Uploaded files and generated outputs are persisted through the bind mounts configured in `docker-compose.yml`.

## API Usage

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

### Upload a CSV

```bash
curl -X POST "http://127.0.0.1:8000/api/upload" \
  -F "file=@backend/examples/experiment_results.csv"
```

The response contains a `file_id` and a compact preview:

```json
{
  "file_id": "abc123",
  "filename": "experiment_results.csv",
  "preview": {
    "columns": ["model", "epoch", "accuracy", "f1", "loss", "lr", "batch_size"],
    "row_count": 9,
    "rows": []
  }
}
```

### Ask the Agent

Use the `file_id` returned by the upload endpoint:

```bash
curl -X POST "http://127.0.0.1:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{"file_id":"abc123","question":"Compare the models, generate charts, and create a short report."}'
```

Response shape:

```json
{
  "answer": "roberta-base performs best based on accuracy (0.8890).",
  "tool_trace": [
    {
      "tool": "compare_models_tool",
      "arguments": {"file_id": "abc123"},
      "result": {
        "best_model": {
          "model": "roberta-base",
          "selection_metric": "accuracy",
          "selection_rule": "highest",
          "value": 0.889
        }
      }
    }
  ],
  "charts": [
    "outputs/charts/abc123_metric_comparison.png",
    "outputs/charts/abc123_training_curve.png"
  ],
  "report_path": "outputs/reports/abc123_experiment_results_report.md"
}
```

The actual `tool_trace` can contain several calls depending on the question. A full analysis request typically invokes CSV reading, schema detection, model comparison, chart generation, issue detection, and report generation.

## Example Questions

```text
Which model performs best in this experiment?
Why does model A perform worse than model B?
Is there any sign of overfitting or unstable loss?
Generate comparison charts and a short experiment report.
```

## Tests

Run all tests from the `backend` directory:

```powershell
python -m pytest -q
```

The test suite covers:

- Health check and CSV upload
- Successful and failed `/api/chat` requests
- LLM provider error conversion
- Schema alias detection
- Numeric metric conversion and best-model selection
- Agent analysis tools, chart generation, and report generation

## Resume Description

**English:** Built a FastAPI-based AI research experiment agent using OpenAI-compatible function calling to analyze machine-learning experiment CSV files. Implemented tool orchestration for schema inspection, model comparison, chart generation, training issue detection, and Markdown report generation, with transparent tool traces for decision visibility.

**中文：** 基于 FastAPI 和 OpenAI-compatible Tool Calling 构建 AI 科研实验分析 Agent，支持上传机器学习实验 CSV，并通过自然语言问题触发字段识别、模型对比、图表生成、训练问题检测和 Markdown 报告生成；API 返回分析结论与完整工具调用轨迹，使 Agent 的决策过程更加透明、可解释。

## Roadmap

- V1.5: Open-source polish and stable demo
- V2: Planner, Memory, and Reflection
- V3: PDF, `train.log`, and `config.yaml` analysis
- V4: LangGraph workflow
- V5: Multi-agent research copilot
