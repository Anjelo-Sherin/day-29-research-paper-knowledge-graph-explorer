"""
GraphScholar AI — Configuration and Constants
Day 29: Research Paper Knowledge Graph Explorer
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"
TESTS_DIR = BASE_DIR / "tests"
DOCS_DIR = BASE_DIR / "docs"

SEED_PAPERS_PATH = DATA_DIR / "seed_papers.json"

# Application Metadata
APP_TITLE = "GraphScholar AI"
APP_SUBTITLE = "Research Paper Knowledge Graph Explorer & NL-to-Cypher Studio"
APP_VERSION = "1.0.0"

# Server Port
DEFAULT_HOST = os.getenv("HOST", "127.0.0.1")
DEFAULT_PORT = int(os.getenv("PORT", "8529"))

# Optional External Services
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Entity Types & Visual Palette
ENTITY_TYPES = ["Paper", "Author", "Method", "Concept", "Dataset"]

ENTITY_COLORS = {
    "Paper": "#6366F1",    # Indigo
    "Author": "#10B981",   # Emerald
    "Method": "#EC4899",   # Rose
    "Concept": "#F59E0B",  # Amber
    "Dataset": "#06B6D4",  # Cyan
}

RELATION_TYPES = [
    "AUTHORED",
    "USES",
    "EVALUATED_ON",
    "ADDRESSES",
    "CITES",
    "SIMILAR_TO",
]

RELATION_COLORS = {
    "AUTHORED": "#10B981",
    "USES": "#EC4899",
    "EVALUATED_ON": "#06B6D4",
    "ADDRESSES": "#F59E0B",
    "CITES": "#818CF8",
    "SIMILAR_TO": "#A78BFA",
}

# Graph Parameters
DEFAULT_SIMILARITY_THRESHOLD = 0.22
MAX_SIMILARITY_EDGES_PER_PAPER = 4
PAGE_RANK_ALPHA = 0.85
