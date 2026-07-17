"""Centralized settings with separate chat and embedding providers."""
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

@dataclass(frozen=True)
class ChatSettings:
    api_key: str
    base_url: str | None
    model: str

def chat_settings() -> ChatSettings:
    return ChatSettings(
        api_key=os.getenv("CHAT_API_KEY") or os.getenv("OPENAI_API_KEY", ""),
        base_url=os.getenv("CHAT_BASE_URL") or os.getenv("OPENAI_BASE_URL"),
        model=os.getenv("CHAT_MODEL") or os.getenv("MODEL_NAME", "gpt-4o-mini"),
    )

def embedding_config() -> dict[str, str]:
    return {
        "provider": os.getenv("EMBEDDING_PROVIDER", "local").lower(),
        "api_key": os.getenv("EMBEDDING_API_KEY", ""),
        "base_url": os.getenv("EMBEDDING_BASE_URL", ""),
        "model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"),
    }
