from pathlib import Path

from fastapi.testclient import TestClient

from app import app


def test_health_endpoint():
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_example_csv_returns_file_id_and_preview():
    client = TestClient(app)
    example_path = Path("examples/experiment_results.csv")

    with example_path.open("rb") as csv_file:
        response = client.post(
            "/api/upload",
            files={"file": ("experiment_results.csv", csv_file, "text/csv")},
        )

    body = response.json()

    assert response.status_code == 200
    assert body["file_id"]
    assert body["filename"] == "experiment_results.csv"
    assert body["preview"]["row_count"] == 9
    assert "accuracy" in body["preview"]["columns"]


def test_chat_requires_existing_file_id():
    client = TestClient(app)

    response = client.post(
        "/api/chat",
        json={"file_id": "missing", "question": "Which model is best?"},
    )

    assert response.status_code == 404
