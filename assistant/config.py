"""Model settings: reads an optional .env file, and lets llm.py use Groq when only GROQ_API_KEY is set."""
import os
from pathlib import Path

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "openai/gpt-oss-120b"


def load_env_file(path: Path = Path(__file__).resolve().parents[1] / ".env") -> None:
    """Read NAME=value lines from .env. Variables already set in the terminal win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, found, value = line.partition("=")
        if found and not name.strip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def use_groq_if_no_other_model() -> None:
    """Fill in the LLM_* variables for Groq. If LLM_BASE_URL is already set, change nothing."""
    key = os.environ.get("GROQ_API_KEY")
    if not key or os.environ.get("LLM_BASE_URL"):
        return
    os.environ["LLM_BASE_URL"] = GROQ_BASE_URL
    os.environ["LLM_API_KEY"] = key
    os.environ.setdefault("LLM_MODEL", GROQ_MODEL)
