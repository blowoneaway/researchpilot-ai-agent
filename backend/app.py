"""
ResearchPilot FastAPI Backend
=============================
Backend MVP for an AI research experiment agent.
"""

import logging
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent import run_agent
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
    file_id: str = Field(..., description="The file_id returned by /api/upload.")
    question: str = Field(..., description="Natural language question for the agent.")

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

    if not file_id:
        raise HTTPException(status_code=400, detail="file_id is required.")
    if not question:
        raise HTTPException(status_code=400, detail="question is required.")

    try:
        get_upload_path(file_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        return run_agent(file_id=file_id, question=question)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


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
