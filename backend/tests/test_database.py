import database


def test_conversation_and_message_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    database.init_db()
    conversation = database.create_conversation("Experiment review")
    database.add_message(conversation["id"], "user", "Which model is best?")
    database.add_message(conversation["id"], "assistant", "Model A", {"sources": []})
    stored = database.get_conversation(conversation["id"])
    assert stored["title"] == "Experiment review"
    assert [item["role"] for item in stored["messages"]] == ["user", "assistant"]
    assert stored["messages"][1]["metadata"] == {"sources": []}


def test_knowledge_metadata_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    database.init_db()
    database.save_knowledge_metadata("kb-1", "paper.pdf", 7)
    assert database.list_knowledge_documents()[0]["chunk_count"] == 7
    assert database.get_knowledge_document("kb-1")["filename"] == "paper.pdf"
