"""
Configuration constants and settings for the support triage agent.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SUPPORT_TICKETS_DIR = PROJECT_ROOT / "support_tickets"
INPUT_CSV = SUPPORT_TICKETS_DIR / "support_tickets.csv"
SAMPLE_CSV = SUPPORT_TICKETS_DIR / "sample_support_tickets.csv"
OUTPUT_CSV = SUPPORT_TICKETS_DIR / "output.csv"
CHROMA_PERSIST_DIR = Path(__file__).resolve().parent / ".chroma_db"

# Corpus directories per company
CORPUS_DIRS = {
    "HackerRank": DATA_DIR / "hackerrank",
    "Claude": DATA_DIR / "claude",
    "Visa": DATA_DIR / "visa",
}

# ──────────────────────────────────────────────
# LLM Settings
# ──────────────────────────────────────────────
# Auto-detect available provider (checked in this order)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# Model names per provider
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
GOOGLE_MODEL = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")

# Generation params — deterministic
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 2048
LLM_SEED = 42

# ──────────────────────────────────────────────
# Retriever Settings
# ──────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1000          # characters per chunk
CHUNK_OVERLAP = 200        # overlap between chunks
TOP_K_RESULTS = 5          # number of docs to retrieve per query

# ──────────────────────────────────────────────
# Classification Constants
# ──────────────────────────────────────────────
VALID_STATUSES = ["replied", "escalated"]
VALID_REQUEST_TYPES = ["product_issue", "feature_request", "bug", "invalid"]

# High-risk keywords that should trigger escalation consideration
HIGH_RISK_KEYWORDS = [
    "fraud", "stolen", "identity theft", "security vulnerability",
    "billing", "refund", "payment", "charge", "subscription",
    "delete account", "data breach", "legal", "lawsuit",
    "urgent", "emergency", "blocked", "locked out",
    "hack", "compromised", "unauthorized",
]

# Escalation-mandatory scenarios
ESCALATION_TRIGGERS = [
    "account compromise",
    "identity theft",
    "security vulnerability",
    "data breach",
    "legal action",
    "service outage",
    "system down",
    "fraud report",
    "score dispute",     # can't change scores
    "refund request",    # can't process refunds
    "ban merchant",      # can't ban merchants
    "restore access",    # can't modify account permissions
]
