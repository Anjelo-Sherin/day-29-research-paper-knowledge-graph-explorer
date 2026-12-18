"""
GraphScholar AI — FastAPI Server & Knowledge Graph API
Day 29: Research Paper Knowledge Graph Explorer
Serves the redesigned interactive web studio and REST endpoints for graph
exploration, NLP entity extraction, semantic embeddings, safe NL-to-Cypher,
live OpenAlex ingestion, and optional Neo4j AuraDB sync.
"""

from __future__ import annotations

from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    APP_SUBTITLE,
    APP_TITLE,
    APP_VERSION,
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_SIMILARITY_THRESHOLD,
    ENTITY_COLORS,
    GEMINI_API_KEY,
    RELATION_COLORS,
    STATIC_DIR,
)
from src.graph_engine import KnowledgeGraphEngine
from src.neo4j_adapter import Neo4jAdapter
from src.nl_to_cypher import GRAPH_SCHEMA_TEXT, NLToCypherEngine
from src.nlp_extractor import extract_entities
from src.openalex_client import search_openalex_papers

# ---------------------------------------------------------------------------
# Initialize Engines
# ---------------------------------------------------------------------------

graph_engine = KnowledgeGraphEngine(similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD)
graph_engine.load_seed_corpus()

neo4j_adapter = Neo4jAdapter()
nl_engine = NLToCypherEngine(
    graph_engine=graph_engine,
    neo4j_adapter=neo4j_adapter,
    gemini_api_key=GEMINI_API_KEY,
)

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title=APP_TITLE,
    description=APP_SUBTITLE,
    version=APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500)
    use_llm: bool = True


class CypherRequest(BaseModel):
    cypher: str = Field(..., min_length=4, max_length=2500)


class ExtractPreviewRequest(BaseModel):
    title: str = Field(..., min_length=2)
    abstract: str = Field(..., min_length=10)
    category: str = ""


class IngestPaperRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=400)
    abstract: str = Field(..., min_length=15, max_length=6000)
    authors: List[str] = Field(default_factory=list)
    year: int = Field(default=2024, ge=1950, le=2030)
    venue: str = "arXiv"
    category: str = "User Ingested"
    url: str = ""
    citations_count: int = Field(default=0, ge=0)
    references: List[str] = Field(default_factory=list)


class GeminiConfigRequest(BaseModel):
    api_key: str = ""


class Neo4jConfigRequest(BaseModel):
    uri: str
    username: str = "neo4j"
    password: str
    database: str = "neo4j"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend assets not built yet.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "app": APP_TITLE,
        "version": APP_VERSION,
        "stats": graph_engine.get_summary_stats(),
        "neo4j": neo4j_adapter.status(),
        "gemini_configured": bool(nl_engine.gemini_api_key),
    }


@app.get("/api/schema")
async def get_schema():
    return {
        "schema_text": GRAPH_SCHEMA_TEXT,
        "entity_colors": ENTITY_COLORS,
        "relation_colors": RELATION_COLORS,
        "sample_questions": [
            "Which methods are used for traffic prediction?",
            "Which datasets evaluate traffic prediction?",
            "Papers citing Attention Is All You Need",
            "Papers similar to Graph WaveNet",
            "Which authors worked on Graph Convolutional Network?",
            "Which methods are used for Knowledge Graph Completion?",
            "Most cited papers in the knowledge graph",
            "Papers published since 2022",
        ],
        "sample_cypher_queries": [
            {
                "label": "Methods for Traffic Prediction",
                "cypher": (
                    "MATCH (m:Method)<-[:USES]-(p:Paper)-[:ADDRESSES]->(c:Concept)\n"
                    "WHERE toLower(c.name) CONTAINS 'traffic prediction'\n"
                    "RETURN m.name AS method, p.title AS paper, c.name AS concept\n"
                    "LIMIT 20"
                ),
            },
            {
                "label": "Papers Citing Transformers",
                "cypher": (
                    "MATCH (citing:Paper)-[:CITES]->(base:Paper)\n"
                    "WHERE toLower(base.title) CONTAINS 'attention is all you need'\n"
                    "RETURN citing.title AS paper, base.title AS cited\n"
                    "LIMIT 20"
                ),
            },
            {
                "label": "Datasets Used with Graph Neural Networks",
                "cypher": (
                    "MATCH (d:Dataset)<-[:EVALUATED_ON]-(p:Paper)-[:USES]->(m:Method)\n"
                    "WHERE toLower(m.name) CONTAINS 'graph'\n"
                    "RETURN d.name AS dataset, p.title AS paper, m.name AS method\n"
                    "LIMIT 20"
                ),
            },
            {
                "label": "Test Safety Guard (Blocked Write Query)",
                "cypher": "MATCH (p:Paper) DETACH DELETE p",
            },
        ],
    }


@app.get("/api/graph")
async def get_graph(
    entity_types: Optional[str] = Query(default=None, description="Comma-separated entity types"),
    relation_types: Optional[str] = Query(default=None, description="Comma-separated relation types"),
    min_year: Optional[int] = Query(default=None),
    max_year: Optional[int] = Query(default=None),
    similarity_threshold: Optional[float] = Query(default=None, ge=0.05, le=0.95),
):
    etypes = [x.strip() for x in entity_types.split(",") if x.strip()] if entity_types else None
    rtypes = [x.strip() for x in relation_types.split(",") if x.strip()] if relation_types else None
    return graph_engine.serialize_graph(
        entity_types=etypes,
        relation_types=rtypes,
        min_year=min_year,
        max_year=max_year,
        similarity_threshold=similarity_threshold,
    )


@app.get("/api/node/{node_id:path}")
async def get_node(node_id: str):
    details = graph_engine.get_node_details(node_id)
    if details is None:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")
    return details


@app.post("/api/ask")
async def ask_graph(req: AskRequest):
    return await nl_engine.ask(req.question, use_llm=req.use_llm)


@app.post("/api/cypher")
async def run_cypher(req: CypherRequest):
    return nl_engine.execute_cypher(
        cypher=req.cypher,
        original_question="Direct Cypher Query",
        translator_mode="direct_cypher",
    )


@app.get("/api/path")
async def shortest_path(
    source: str = Query(..., description="Source node ID"),
    target: str = Query(..., description="Target node ID"),
):
    return graph_engine.find_shortest_path(source, target)


@app.post("/api/extract-preview")
async def preview_extraction(req: ExtractPreviewRequest):
    res = extract_entities(req.title, req.abstract, req.category)
    return {
        "methods": res.methods,
        "concepts": res.concepts,
        "datasets": res.datasets,
        "keyphrases": res.keyphrases,
        "resolutions": res.resolutions,
    }


@app.post("/api/ingest")
async def ingest_paper(req: IngestPaperRequest):
    result = graph_engine.ingest_paper(
        title=req.title,
        abstract=req.abstract,
        authors=req.authors,
        year=req.year,
        venue=req.venue,
        category=req.category,
        url=req.url,
        citations_count=req.citations_count,
        references=req.references,
    )
    return {
        "ok": True,
        **result,
        "stats": graph_engine.get_summary_stats(),
    }


@app.get("/api/openalex/search")
async def openalex_search(
    q: str = Query(..., min_length=2),
    limit: int = Query(default=8, ge=1, le=15),
):
    return await search_openalex_papers(q, per_page=limit)


@app.get("/api/analytics")
async def get_analytics():
    return graph_engine.get_analytics()


@app.get("/api/export/cypher", response_class=PlainTextResponse)
async def export_cypher():
    return graph_engine.export_cypher_script()


@app.post("/api/settings/gemini")
async def set_gemini_key(req: GeminiConfigRequest):
    nl_engine.set_gemini_key(req.api_key)
    return {
        "ok": True,
        "gemini_configured": bool(nl_engine.gemini_api_key),
    }


@app.post("/api/settings/neo4j/connect")
async def connect_neo4j(req: Neo4jConfigRequest):
    res = neo4j_adapter.connect(
        uri=req.uri,
        username=req.username,
        password=req.password,
        database=req.database,
    )
    return res


@app.post("/api/settings/neo4j/sync")
async def sync_neo4j():
    return neo4j_adapter.sync_graph(graph_engine)


@app.post("/api/settings/neo4j/disconnect")
async def disconnect_neo4j():
    neo4j_adapter.disconnect()
    return neo4j_adapter.status()


if __name__ == "__main__":
    uvicorn.run("app:app", host=DEFAULT_HOST, port=DEFAULT_PORT, reload=False)
