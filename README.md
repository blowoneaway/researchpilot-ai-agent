# ResearchPilot

ResearchPilot is a FastAPI-based AI research experiment agent that uses OpenAI-compatible function calling to analyze machine learning experiment CSV files.

It is designed as a compact AI Engineering project: upload an experiment CSV, ask a natural language question, and get an evidence-based answer with transparent tool traces, generated charts, and an optional Markdown report.

## Highlights

- AI Agent for machine learning experiment analysis
- OpenAI-compatible Tool Calling, including DeepSeek-compatible configuration
- Transparent `tool_trace` for agent decision visibility
- CSV experiment analysis with schema detection
- Model comparison across accuracy, F1, and loss metrics
- Chart generation for model metrics and training curves
- Training issue detection for loss oscillation, increasing loss, and possible instability
- Markdown report generation for shareable experiment summaries

## Tech Stack

- Python
- FastAPI
- Pandas
- Matplotlib
- OpenAI-compatible API / DeepSeek
- Pydantic
- Uvicorn

## Agent Workflow

```mermaid
flowchart TD
    A[User uploads CSV] --> B[FastAPI Backend]
    B --> C[File Parser]
    C --> D[LLM Agent]
    D --> E{Tool Calling}
    E --> F[Schema Detection Tool]
    E --> G[Model Comparison Tool]
    E --> H[Chart Generation Tool]
    E --> I[Training Issue Detection Tool]
    E --> L[Markdown Report Tool]
    F --> J[Tool Trace]
    G --> J
    H --> J
    I --> J
    L --> J
    J --> K[Final Answer + Charts + Markdown Report]
```

## Project Structure

```text
researchpilot-ai-agent/
|-- backend/
|   |-- app.py
|   |-- agent.py
|   |-- Dockerfile
|   |-- requirements.txt
|   |-- .env.example
|   |-- examples/
|   |   `-- experiment_results.csv
|   |-- outputs/
|   |   |-- .gitkeep
|   |   |-- charts/
|   |   |   `-- .gitkeep
|   |   `-- reports/
|   |       `-- .gitkeep
|   |-- tests/
|   |-- tools/
|   `-- uploads/
|       `-- .gitkeep
|-- docs/
|   `-- images/
|       `-- .gitkeep
|-- docker-compose.yml
`-- README.md
```

## Local Setup

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create `backend/.env` from `backend/.env.example`:

```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini
```

You can replace the base URL and model with DeepSeek or another OpenAI-compatible provider:

```env
OPENAI_BASE_URL=https://api.deepseek.com
MODEL_NAME=deepseek-chat
```

Start the API:

```bash
uvicorn app:app --reload
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## Docker

From the project root:

```bash
docker compose up --build
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

## API Usage

### `POST /api/upload`

Uploads a CSV file and returns a `file_id` plus a compact preview.

```bash
curl -X POST "http://127.0.0.1:8000/api/upload" \
  -F "file=@examples/experiment_results.csv"
```

Example response:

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

### `POST /api/chat`

Asks the agent a natural language question about an uploaded CSV.

```bash
curl -X POST "http://127.0.0.1:8000/api/chat" \
  -H "Content-Type: application/json" \
  -d '{"file_id":"abc123","question":"Which model performs best? Generate charts and a short report."}'
```

Response fields:

```json
{
  "answer": "...",
  "tool_trace": [],
  "charts": [],
  "report_path": "..."
}
```

Example response:

```json
{
  "answer": "RoBERTa performs best, with the highest accuracy and F1 score in the final epoch.",
  "tool_trace": [
    {
      "tool": "compare_models_tool",
      "arguments": {"file_id": "abc123"},
      "result": {
        "best_model": {
          "model": "RoBERTa",
          "selection_metric": "accuracy",
          "selection_rule": "highest",
          "value": 0.88
        }
      }
    },
    {
      "tool": "plot_metrics_tool",
      "arguments": {"file_id": "abc123"},
      "result": {
        "charts": ["outputs/charts/abc123_metric_comparison.png"]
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

## Example Questions

```text
Which model performs best in this experiment?
Why does model A perform worse than model B?
Is there any sign of overfitting?
Generate a short experiment summary.
```

## Screenshots

> Add Swagger UI screenshot here: `docs/images/swagger.png`
> Add tool_trace response screenshot here: `docs/images/tool_trace.png`

## Resume Description

ResearchPilot: Built a FastAPI-based AI research experiment agent using OpenAI-compatible function calling to analyze machine learning experiment CSVs. Implemented tool orchestration for schema inspection, model comparison, chart generation, and training issue detection, returning transparent tool traces for agent decision visibility.

ResearchPilot：基于 FastAPI + OpenAI-compatible Tool Calling 构建 AI 科研实验分析 Agent，支持上传机器学习实验 CSV，通过自然语言提问触发字段识别、模型对比、图表生成和训练问题检测等工具调用，返回分析结论、图表与透明 tool_trace，体现 Agent 决策过程可解释性。

## Roadmap

- V1.5: Open-source polish
- V2: Planner + Memory + Reflection
- V3: PDF / train.log / config.yaml analysis
- V4: LangGraph workflow
- V5: Multi-agent research copilot

## Run Tests

```bash
cd backend
pytest
```
