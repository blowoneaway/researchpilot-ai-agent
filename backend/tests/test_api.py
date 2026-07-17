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
    }

    def fake_run_agent(file_id: str, question: str) -> dict:
        assert file_id == upload["file_id"]
        assert question == "Which model performs best?"
        return expected

    monkeypatch.setattr("app.run_agent", fake_run_agent)

    response = client.post(
        "/api/chat",
        json={
            "file_id": upload["file_id"],
            "question": "Which model performs best?",
        },
    )

    assert response.status_code == 200
    assert response.json() == expected


def test_chat_converts_llm_failure_to_api_error(monkeypatch):
    upload = _upload_example_csv()

    def failing_run_agent(file_id: str, question: str) -> dict:
        raise RuntimeError("LLM request failed: provider unavailable")

    monkeypatch.setattr("app.run_agent", failing_run_agent)

    response = client.post(
        "/api/chat",
        json={"file_id": upload["file_id"], "question": "Analyze this file."},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "LLM request failed: provider unavailable"
