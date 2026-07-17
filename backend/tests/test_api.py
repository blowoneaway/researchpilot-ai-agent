from pathlib import Path

from fastapi.testclient import TestClient

from app import app


client = TestClient(app)


def _upload_example_csv() -> dict:
    example_path = Path("examples/experiment_results.csv")
    with example_path.open("rb") as csv_file:
        response = client.post(
            "/api/upload",
            files={"file": ("experiment_results.csv", csv_file, "text/csv")},
        )
    assert response.status_code == 200
    return response.json()


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_conversation_api_roundtrip(monkeypatch, tmp_path):
    import database
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "api.db")
    database.init_db()
    created = client.post("/api/conversations", json={"title": "Demo"})
    assert created.status_code == 200
    conversation_id = created.json()["id"]
    assert client.get(f"/api/conversations/{conversation_id}").json()["title"] == "Demo"


def test_upload_example_csv_returns_file_id_and_preview():
    body = _upload_example_csv()
    assert body["file_id"]
    assert body["filename"] == "experiment_results.csv"
    assert body["preview"]["row_count"] == 9
    assert "accuracy" in body["preview"]["columns"]


def test_chat_requires_existing_file_id():
    response = client.post(
        "/api/chat",
        json={"file_id": "missing", "question": "Which model is best?"},
    )

    assert response.status_code == 404


def test_chat_returns_agent_result_for_uploaded_file(monkeypatch):
    upload = _upload_example_csv()
    expected = {
        "answer": "roberta-base performs best.",
        "tool_trace": [
            {
                "tool": "compare_models_tool",
                "arguments": {"file_id": upload["file_id"]},
                "result": {"best_model": {"model": "roberta-base"}},
            }
        ],
        "charts": [],
        "report_path": None,
        "sources": [],
        "route": "csv",
    }

    def fake_run_agent(question: str, file_id: str, knowledge_id: str) -> dict:
        assert file_id == upload["file_id"]
        assert question == "Which model performs best?"
        return expected

    monkeypatch.setattr("app.run_research_graph", fake_run_agent)

    response = client.post(
        "/api/chat",
        json={
            "file_id": upload["file_id"],
            "question": "Which model performs best?",
        },
    )

    assert response.status_code == 200
    assert response.json() == {**expected, "conversation_id": None}


def test_chat_converts_llm_failure_to_api_error(monkeypatch):
    upload = _upload_example_csv()

    def failing_run_agent(question: str, file_id: str, knowledge_id: str) -> dict:
        raise RuntimeError("LLM request failed: provider unavailable")

    monkeypatch.setattr("app.run_research_graph", failing_run_agent)

    response = client.post(
        "/api/chat",
        json={"file_id": upload["file_id"], "question": "Analyze this file."},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "LLM request failed: provider unavailable"


def test_chat_stream_returns_sse_events(monkeypatch):
    upload = _upload_example_csv()

    def fake_stream(question, file_id, knowledge_id):
        yield {"event": "route", "data": {"route": "csv"}}
        yield {"event": "result", "data": {"answer": "done", "route": "csv", "tool_trace": [], "sources": [], "charts": [], "report_path": None}}

    monkeypatch.setattr("app.stream_research_graph", fake_stream)
    response = client.post("/api/chat/stream", json={"file_id": upload["file_id"], "question": "Analyze"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: route" in response.text
    assert "event: result" in response.text


def test_knowledge_status_endpoint(monkeypatch, tmp_path):
    import database
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "knowledge-api.db")
    database.init_db()
    database.save_knowledge_metadata("kb-demo", "paper.md", 3, "ready")
    response = client.get("/api/knowledge/kb-demo")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"
