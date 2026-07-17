from workflow import _after_csv, _after_route, route_question, stream_research_graph


def test_router_selects_csv_when_only_csv_is_available():
    result = route_question({"question": "Which model is best?", "file_id": "csv-1", "knowledge_id": ""})
    assert result["route"] == "csv"
    assert result["tool_trace"][0]["tool"] == "langgraph_router"


def test_router_selects_rag_when_only_knowledge_is_available():
    assert route_question({"question": "Summarize the paper", "file_id": "", "knowledge_id": "kb-1"})["route"] == "rag"


def test_graph_branching_for_combined_evidence():
    assert _after_route({"route": "both"}) == "csv"
    assert _after_csv({"route": "both"}) == "rag"


def test_stream_workflow_emits_progress_and_result(monkeypatch):
    states = [
        {"route": "csv", "tool_trace": [{"tool": "langgraph_router", "result": {"route": "csv"}}]},
        {"route": "csv", "tool_trace": [{"tool": "langgraph_router"}, {"tool": "compare_models_tool"}]},
        {"route": "csv", "tool_trace": [], "answer": "Model A wins", "sources": [], "charts": []},
    ]
    monkeypatch.setattr("workflow.research_graph.stream", lambda *args, **kwargs: iter(states))
    events = list(stream_research_graph("best?", "file-1", ""))
    assert events[0]["event"] == "started"
    assert any(item["event"] == "route" for item in events)
    assert events[-1]["event"] == "result"
