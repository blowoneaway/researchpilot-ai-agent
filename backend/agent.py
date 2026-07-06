"""OpenAI-compatible tool-calling agent for ResearchPilot."""

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from tools.agent_tools import TOOL_FUNCTIONS, TOOL_SCHEMAS


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DEFAULT_MODEL = "gpt-4o-mini"
MAX_TOOL_ROUNDS = 6


SYSTEM_PROMPT = """
You are ResearchPilot, an AI Research Experiment Agent.

You answer questions about uploaded machine learning experiment CSV files.
Use tools when you need data, schema, model comparison, charts, or training issue
analysis. Be concise, evidence-based, and explain which result supports your
conclusion. Do not invent metrics that are not present in tool results.
For best-model questions, call compare_models_tool. For chart requests, call
plot_metrics_tool. For report requests, call generate_report_tool.
""".strip()


def run_agent(file_id: str, question: str) -> dict:
    """Run the LLM agent and return answer, tool trace, and generated charts."""
    client = _build_client()
    model = os.getenv("MODEL_NAME") or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"file_id: {file_id}\n"
                f"question: {question}\n\n"
                "Use the available tools as needed. Always use this file_id for tool calls."
            ),
        },
    ]

    tool_trace: list[dict[str, Any]] = []
    charts: list[str] = []
    report_path: str | None = None

    for _ in range(MAX_TOOL_ROUNDS):
        response = _create_chat_completion(
            client,
            model=model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.2,
        )
        message = response.choices[0].message

        if not message.tool_calls:
            return {
                "answer": _answer_or_fallback(message.content, tool_trace),
                "tool_trace": tool_trace,
                "charts": charts,
                "report_path": report_path,
            }

        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    tool_call.model_dump()
                    for tool_call in message.tool_calls
                ],
            }
        )

        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name
            tool_args = _parse_tool_args(tool_call.function.arguments)
            tool_args["file_id"] = file_id

            result = _execute_tool(tool_name, tool_args)
            trace_item = {
                "tool": tool_name,
                "arguments": tool_args,
                "result": _compact_result(result),
            }
            tool_trace.append(trace_item)

            if tool_name == "plot_metrics_tool":
                charts.extend(result.get("charts", []))
            if tool_name == "generate_report_tool":
                report_path = result.get("report_path")
                charts.extend(
                    chart
                    for chart in result.get("charts", [])
                    if chart not in charts
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    final_response = _create_chat_completion(
        client,
        model=model,
        messages=[
            *messages,
            {
                "role": "user",
                "content": "Summarize the analysis using the tool results already provided.",
            },
        ],
        temperature=0.2,
    )

    return {
        "answer": _answer_or_fallback(
            final_response.choices[0].message.content,
            tool_trace,
        ),
        "tool_trace": tool_trace,
        "charts": charts,
        "report_path": report_path,
    }


def _build_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it before calling /api/chat."
        )

    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


def _create_chat_completion(client: OpenAI, **kwargs):
    try:
        return client.chat.completions.create(**kwargs)
    except OpenAIError as exc:
        raise RuntimeError(f"LLM request failed: {exc}") from exc


def _parse_tool_args(raw_arguments: str) -> dict:
    try:
        parsed = json.loads(raw_arguments or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _execute_tool(tool_name: str, tool_args: dict) -> dict:
    tool = TOOL_FUNCTIONS.get(tool_name)
    if not tool:
        return {"error": f"Unknown tool: {tool_name}"}
    return tool(**tool_args)


def _compact_result(result: Any) -> Any:
    """Keep tool_trace readable for API responses and demos."""
    if not isinstance(result, dict):
        return result

    compact = dict(result)
    rows = compact.get("rows")
    if isinstance(rows, list) and len(rows) > 3:
        compact["rows"] = rows[:3]
        compact["rows_truncated"] = len(rows) - 3
    return compact


def _answer_or_fallback(content: str | None, tool_trace: list[dict[str, Any]]) -> str:
    """Return model content, or a compact deterministic summary if it is empty."""
    if content and content.strip():
        return content

    for trace_item in reversed(tool_trace):
        result = trace_item.get("result")
        if not isinstance(result, dict):
            continue

        best_model = result.get("best_model")
        if isinstance(best_model, dict) and "model" in best_model:
            metric = best_model.get("selection_metric", "selected metric")
            value = best_model.get("value")
            if isinstance(value, (int, float)):
                value_text = f"{value:.4f}"
            else:
                value_text = str(value)
            return (
                f"{best_model['model']} performs best based on {metric} "
                f"({value_text}). See tool_trace for the full comparison details."
            )

        summary = result.get("summary")
        if isinstance(summary, str) and summary.strip():
            return summary

    if tool_trace:
        return "Analysis completed. See tool_trace for the executed tools and results."
    return "No analysis result was produced."
