"""
config.py
=========
Configuration globale : variables d'environnement, logging, factory LLM.
"""

import os
import logging
from datetime import date

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

# ─────────────────────────────────────────────────────────────────────────────
load_dotenv()
os.environ.setdefault("USER_AGENT", "financial-bot/1.0")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ── Constantes ────────────────────────────────────────────────────────────────
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DB_URL      = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://user:password@localhost:5532/ai",
)
MAX_MSG_LEN = 4096
TODAY       = date.today().isoformat()


# ── Factory LLM ───────────────────────────────────────────────────────────────
def get_llm() -> ChatOllama:
    return ChatOllama(model="llama3.1", base_url=OLLAMA_HOST)
