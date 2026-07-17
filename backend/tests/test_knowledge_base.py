from pathlib import Path

import knowledge_base


def test_load_and_split_text_document(tmp_path, monkeypatch):
    path = tmp_path / "paper.md"
    path.write_text("ResearchPilot uses retrieval evidence. " * 20, encoding="utf-8")
    documents = knowledge_base._load_document(path)
    assert documents[0].page_content.startswith("ResearchPilot")


def test_rejects_unsupported_knowledge_file():
    try:
        knowledge_base.save_knowledge_file("payload.exe", b"content")
    except ValueError as exc:
        assert "PDF, TXT, or Markdown" in str(exc)
    else:
        raise AssertionError("Unsupported knowledge file was accepted")
