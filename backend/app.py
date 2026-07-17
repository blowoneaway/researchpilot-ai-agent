"""
ResearchPilot FastAPI Backend
=============================
Backend MVP for an AI research experiment agent.
"""

import logging
import json
from pathlib import Path
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import run_agent
from workflow import run_research_graph, stream_research_graph
from database import (
    add_message, create_conversation, get_conversation, get_knowledge_document, init_db,
    list_conversations, list_knowledge_documents, save_knowledge_metadata,
)
from tools.agent_tools import build_file_preview, get_upload_path
from tools.file_reader import read_csv


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"


class ChatRequest(BaseModel):
    file_id: str = Field("", description="The file_id returned by /api/upload.")
    question: str = Field(..., description="Natural language question for the agent.")
    conversation_id: str | None = None
    knowledge_id: str | None = None

app = FastAPI(
    title="ResearchPilot API",
    description="AI research experiment agent for CSV-based model analysis.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

init_db()


@app.get("/health")
def health() -> dict:
    """Health-check endpoint."""
    return {"status": "ok", "service": "researchpilot"}


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict:
    """Upload a CSV file and return a file id plus schema preview."""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    file_id = uuid4().hex
    upload_path = await _save_upload(file, filename, file_id)
    logger.info("Saved upload: %s", upload_path)

    try:
        dataframe = read_csv(upload_path)
    except ValueError as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "file_id": file_id,
        "filename": Path(filename).name,
        "preview": build_file_preview(dataframe),
    }


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict:
    """Ask the ResearchPilot agent a question about an uploaded CSV."""
    file_id = request.file_id.strip()
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="question is required.")

    if file_id:
        try:
            get_upload_path(file_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not file_id and not request.knowledge_id:
        raise HTTPException(status_code=400, detail="file_id or knowledge_id is required.")

    try:
        result = run_research_graph(question, file_id, request.knowledge_id or "")
        result["conversation_id"] = request.conversation_id
        if request.conversation_id:
            add_message(request.conversation_id, "user", question, {"file_id": file_id, "knowledge_id": request.knowledge_id})
            add_message(request.conversation_id, "assistant", result["answer"], result)
        return result
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """Stream LangGraph route, tool, retrieval, and final-result events over SSE."""
    file_id = request.file_id.strip()
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required.")
    if file_id:
        try:
            get_upload_path(file_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not file_id and not request.knowledge_id:
        raise HTTPException(status_code=400, detail="file_id or knowledge_id is required.")

    def events():
        try:
            if request.conversation_id:
                add_message(request.conversation_id, "user", question, {"file_id": file_id, "knowledge_id": request.knowledge_id})
            for item in stream_research_graph(question, file_id, request.knowledge_id or ""):
                if item["event"] == "result":
                    item["data"]["conversation_id"] = request.conversation_id
                    if request.conversation_id:
                        add_message(request.conversation_id, "assistant", item["data"]["answer"], item["data"])
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
        except Exception as exc:
            logger.exception("Streaming workflow failed")
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# Backward-compatible endpoint for the earlier fixed-pipeline MVP.
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    upload_response = await upload_csv(file)
    question = (
        "Inspect the experiment schema, compare all models, generate charts, "
        "detect training issues, and summarize the main conclusion."
    )
    return run_agent(file_id=upload_response["file_id"], question=question)


async def _save_upload(file: UploadFile, filename: str, file_id: str) -> Path:
    """Persist an uploaded file to the uploads directory."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    safe_name = Path(filename).name
    upload_path = UPLOAD_DIR / f"{file_id}_{safe_name}"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    upload_path.write_bytes(content)
    return upload_path


class ConversationRequest(BaseModel):
    title: str = "New conversation"


@app.get("/api/conversations")
def conversations() -> list[dict]:
    return list_conversations()


@app.post("/api/conversations")
def new_conversation(request: ConversationRequest) -> dict:
    return create_conversation(request.title)


@app.get("/api/conversations/{conversation_id}")
def conversation(conversation_id: str) -> dict:
    try:
        return get_conversation(conversation_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/knowledge")
def knowledge_documents() -> list[dict]:
    return list_knowledge_documents()


@app.get("/api/knowledge/{knowledge_id}")
def knowledge_document(knowledge_id: str) -> dict:
    try:
        return get_knowledge_document(knowledge_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/knowledge", status_code=202)
async def upload_knowledge(background_tasks: BackgroundTasks, file: UploadFile = File(...)) -> dict:
    knowledge_id = ""
    filename = Path(file.filename or "document").name
    try:
        from knowledge_base import save_knowledge_file
        knowledge_id, path = save_knowledge_file(file.filename or "", await file.read())
        save_knowledge_metadata(knowledge_id, filename, 0, "indexing")
        background_tasks.add_task(_index_knowledge_document, knowledge_id, path, filename)
        return {"knowledge_id": knowledge_id, "filename": filename, "chunk_count": 0, "status": "indexing"}
    except Exception as exc:
        if knowledge_id:
            save_knowledge_metadata(knowledge_id, filename, 0, "failed")
        logger.exception("Knowledge indexing failed")
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _index_knowledge_document(knowledge_id: str, path: Path, filename: str) -> None:
    try:
        from knowledge_base import index_document
        result = index_document(knowledge_id, path)
        save_knowledge_metadata(knowledge_id, result["filename"], result["chunk_count"], "ready")
    except Exception:
        save_knowledge_metadata(knowledge_id, filename, 0, "failed")
        logger.exception("Background knowledge indexing failed")


FRONTEND_DIR = BASE_DIR.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=BASE_DIR / "outputs"), name="generated-outputs")
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    def frontend() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")
