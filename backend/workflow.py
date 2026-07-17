"""LangGraph workflow combining CSV tools and RAG evidence."""
import json
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from agent import run_agent
from knowledge_base import retrieve_knowledge
from settings import chat_settings


class ResearchState(TypedDict, total=False):
    question: str
    file_id: str
    knowledge_id: str
    route: Literal["csv", "rag", "both"]
    csv_result: dict
    sources: list[dict]
    answer: str
    tool_trace: list[dict]
    charts: list[str]
    report_path: str | None


def _client() -> OpenAI:
    config = chat_settings()
    if not config.api_key:
        raise RuntimeError("CHAT_API_KEY is not set.")
    return OpenAI(api_key=config.api_key, base_url=config.base_url or None)


def route_question(state: ResearchState) -> dict:
    if not state.get("file_id"):
        route = "rag"
    elif not state.get("knowledge_id"):
        route = "csv"
    else:
        prompt = (
            "Classify the research question. Return only csv, rag, or both. "
            "csv means experiment metrics; rag means document knowledge; both means synthesis.\n"
            f"Question: {state['question']}"
        )
        try:
            response = _client().chat.completions.create(
                model=chat_settings().model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            candidate = (response.choices[0].message.content or "").strip().lower()
            route = candidate if candidate in {"csv", "rag", "both"} else "both"
        except Exception:
            route = "both"
    trace = {"tool": "langgraph_router", "arguments": {"question": state["question"]}, "result": {"route": route}}
    return {"route": route, "tool_trace": [trace]}


def analyze_csv(state: ResearchState) -> dict:
    result = run_agent(state["file_id"], state["question"])
    return {
        "csv_result": result,
        "tool_trace": state.get("tool_trace", []) + result.get("tool_trace", []),
        "charts": result.get("charts", []),
        "report_path": result.get("report_path"),
    }


def retrieve_rag(state: ResearchState) -> dict:
    result = retrieve_knowledge(state["question"], state["knowledge_id"])
    trace = {"tool": "rag_retriever", "arguments": {"knowledge_id": state["knowledge_id"], "query": state["question"]}, "result": {"source_count": result["source_count"]}}
    return {"sources": result["sources"], "tool_trace": state.get("tool_trace", []) + [trace]}


def synthesize(state: ResearchState) -> dict:
    csv_result = state.get("csv_result", {})
    sources = state.get("sources", [])
    if csv_result and not sources:
        return {"answer": csv_result["answer"]}
    evidence = {
        "csv_analysis": csv_result.get("answer"),
        "csv_tool_results": csv_result.get("tool_trace", []),
        "document_sources": sources,
    }
    try:
        response = _client().chat.completions.create(
            model=chat_settings().model,
            messages=[
                {"role": "system", "content": "You are ResearchPilot. Synthesize only the supplied evidence, cite document filenames, distinguish measured results from background knowledge, and state limitations."},
                {"role": "user", "content": f"Question: {state['question']}\nEvidence:\n{json.dumps(evidence, ensure_ascii=False)}"},
            ],
            temperature=0.1,
        )
    except Exception as exc:
        raise RuntimeError(f"Evidence synthesis failed: {exc}") from exc
    return {"answer": response.choices[0].message.content or "No answer produced."}


def _after_route(state: ResearchState) -> str:
    return "csv" if state["route"] in {"csv", "both"} else "rag"


def _after_csv(state: ResearchState) -> str:
    return "rag" if state["route"] == "both" else "synthesize"


builder = StateGraph(ResearchState)
builder.add_node("router", route_question)
builder.add_node("csv_agent", analyze_csv)
builder.add_node("rag_retriever", retrieve_rag)
builder.add_node("synthesizer", synthesize)
builder.add_edge(START, "router")
builder.add_conditional_edges("router", _after_route, {"csv": "csv_agent", "rag": "rag_retriever"})
builder.add_conditional_edges("csv_agent", _after_csv, {"rag": "rag_retriever", "synthesize": "synthesizer"})
builder.add_edge("rag_retriever", "synthesizer")
builder.add_edge("synthesizer", END)
research_graph = builder.compile()


def run_research_graph(question: str, file_id: str = "", knowledge_id: str = "") -> dict:
    state = research_graph.invoke({"question": question, "file_id": file_id, "knowledge_id": knowledge_id})
    return {
        "answer": state["answer"],
        "route": state["route"],
        "tool_trace": state.get("tool_trace", []),
        "sources": state.get("sources", []),
        "charts": state.get("charts", []),
        "report_path": state.get("report_path"),
    }


def stream_research_graph(question: str, file_id: str = "", knowledge_id: str = ""):
    """Yield observable workflow events while LangGraph executes."""
    yield {"event": "started", "data": {"message": "Research workflow started."}}
    seen_route = None
    seen_tools = 0
    seen_sources = False
    final_state = {}
    for state in research_graph.stream(
        {"question": question, "file_id": file_id, "knowledge_id": knowledge_id},
        stream_mode="values",
    ):
        final_state = state
        route = state.get("route")
        if route and route != seen_route:
            seen_route = route
            yield {"event": "route", "data": {"route": route}}
        traces = state.get("tool_trace", [])
        for trace in traces[seen_tools:]:
            yield {"event": "tool", "data": {"tool": trace.get("tool"), "result": trace.get("result", {})}}
        seen_tools = len(traces)
        if state.get("sources") and not seen_sources:
            seen_sources = True
            yield {"event": "retrieval", "data": {"source_count": len(state["sources"])}}
    if "answer" not in final_state:
        raise RuntimeError("Workflow completed without an answer.")
    yield {
        "event": "result",
        "data": {
            "answer": final_state["answer"],
            "route": final_state.get("route"),
            "tool_trace": final_state.get("tool_trace", []),
            "sources": final_state.get("sources", []),
            "charts": final_state.get("charts", []),
            "report_path": final_state.get("report_path"),
        },
    }
