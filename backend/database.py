"""SQLite persistence for conversations and knowledge metadata."""
import json, os, sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("DATABASE_PATH", BASE_DIR / "data" / "researchpilot.db"))

def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB_PATH); db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    return db

def init_db():
    with _connect() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL, FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE);
        CREATE TABLE IF NOT EXISTS knowledge_documents (id TEXT PRIMARY KEY, filename TEXT NOT NULL, chunk_count INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL, created_at TEXT NOT NULL);
        """)

def _now(): return datetime.now(timezone.utc).isoformat()

def create_conversation(title="New conversation"):
    conversation_id, now = uuid4().hex, _now()
    with _connect() as db: db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)", (conversation_id, title.strip()[:80] or "New conversation", now, now))
    return get_conversation(conversation_id)

def list_conversations():
    with _connect() as db: return [dict(row) for row in db.execute("SELECT * FROM conversations ORDER BY updated_at DESC").fetchall()]

def get_conversation(conversation_id):
    with _connect() as db:
        row = db.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if not row: raise KeyError("Conversation not found.")
        messages = db.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at", (conversation_id,)).fetchall()
    return {**dict(row), "messages": [{**dict(m), "metadata": json.loads(m["metadata"])} for m in messages]}

def add_message(conversation_id, role, content, metadata=None):
    message_id, now = uuid4().hex, _now()
    with _connect() as db:
        if not db.execute("SELECT 1 FROM conversations WHERE id = ?", (conversation_id,)).fetchone(): raise KeyError("Conversation not found.")
        db.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)", (message_id, conversation_id, role, content, json.dumps(metadata or {}, ensure_ascii=False), now))
        db.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
    return {"id": message_id, "role": role, "content": content, "metadata": metadata or {}, "created_at": now}

def save_knowledge_metadata(document_id, filename, chunk_count, status="ready"):
    with _connect() as db: db.execute("INSERT OR REPLACE INTO knowledge_documents VALUES (?, ?, ?, ?, ?)", (document_id, filename, chunk_count, status, _now()))

def list_knowledge_documents():
    with _connect() as db: return [dict(row) for row in db.execute("SELECT * FROM knowledge_documents ORDER BY created_at DESC").fetchall()]

def get_knowledge_document(document_id):
    with _connect() as db:
        row = db.execute("SELECT * FROM knowledge_documents WHERE id = ?", (document_id,)).fetchone()
    if not row:
        raise KeyError("Knowledge document not found.")
    return dict(row)
