"""
Comprehensive test suite for GraphScholar AI (Day 29: Research Paper Knowledge Graph Explorer).
Covers NLP entity extraction & resolution, semantic embeddings, graph analytics & path finding,
Cypher Read-Only Safety Guard, NL-to-Cypher execution, and FastAPI endpoints.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import app
from src.graph_engine import KnowledgeGraphEngine
from src.nl_to_cypher import NLToCypherEngine, validate_cypher_safety
from src.nlp_extractor import extract_entities, extract_mmr_keyphrases, normalize_entity_mention
from src.openalex_client import reconstruct_abstract


# ---------------------------------------------------------------------------
# NLP Extraction & Entity Resolution Tests
# ---------------------------------------------------------------------------

def test_extract_entities_and_resolution():
    res = extract_entities(
        title="STGCN for Urban Traffic Forecasting",
        abstract=(
            "We apply GCNs and spatial-temporal graph convolutional networks to "
            "traffic speed prediction evaluated on METR-LA and PEMS-BAY benchmarks."
        ),
    )
    assert "Graph Convolutional Network" in res.methods
    assert "Spatio-Temporal Graph Convolution" in res.methods
    assert "Traffic Prediction" in res.concepts
    assert "METR-LA" in res.datasets
    assert "PEMS-BAY" in res.datasets
    # Verify entity resolution normalized acronyms/synonyms
    canonical_targets = {r["canonical"] for r in res.resolutions}
    assert "Traffic Prediction" in canonical_targets


def test_mmr_keyphrases_fallback():
    kps = extract_mmr_keyphrases(
        "Quantum error correction codes using topological stabilizer lattices improve fault tolerant qubit coherence.",
        top_n=4,
    )
    assert len(kps) >= 2


def test_normalize_entity_mention():
    canon, etype = normalize_entity_mention("GCN")
    assert canon == "Graph Convolutional Network"
    assert etype == "Method"

    canon2, etype2 = normalize_entity_mention("traffic forecasting")
    assert canon2 == "Traffic Prediction"
    assert etype2 == "Concept"


# ---------------------------------------------------------------------------
# Knowledge Graph, Embeddings & Path Finder Tests
# ---------------------------------------------------------------------------

def test_seed_graph_build_and_analytics():
    engine = KnowledgeGraphEngine()
    count = engine.load_seed_corpus()
    assert count >= 30

    stats = engine.get_summary_stats()
    assert stats["entity_counts"]["Paper"] == count
    assert stats["entity_counts"]["Method"] >= 10
    assert stats["entity_counts"]["Concept"] >= 8
    assert stats["entity_counts"]["Dataset"] >= 10
    assert stats["relation_counts"]["CITES"] >= 20
    assert stats["relation_counts"]["SIMILAR_TO"] >= 10

    analytics = engine.get_analytics()
    assert len(analytics["top_papers"]) == 10
    assert len(analytics["entity_resolutions"]) > 0


def test_shortest_path_between_transformer_and_traffic():
    engine = KnowledgeGraphEngine()
    engine.load_seed_corpus()
    res = engine.find_shortest_path("method:transformer", "concept:traffic-prediction")
    assert res["found"] is True
    assert res["hops"] >= 1
    assert res["node_ids"][0] == "method:transformer"
    assert res["node_ids"][-1] == "concept:traffic-prediction"


def test_live_paper_ingestion_updates_graph():
    engine = KnowledgeGraphEngine()
    engine.load_seed_corpus()
    before = engine.get_summary_stats()["entity_counts"]["Paper"]

    added = engine.ingest_paper(
        title="NeuroTraffic: Diffusion Models for Highway Traffic Prediction",
        abstract=(
            "We combine Denoising Diffusion Probabilistic Models with Graph Attention Networks "
            "for probabilistic traffic forecasting evaluated on METR-LA and PeMS04."
        ),
        authors=["Alex Rivera", "Priya Patel"],
        year=2025,
        venue="NeurIPS",
    )
    after = engine.get_summary_stats()["entity_counts"]["Paper"]
    assert after == before + 1
    assert "Diffusion Model" in added["extraction"]["methods"]
    assert "Traffic Prediction" in added["extraction"]["concepts"]
    assert "METR-LA" in added["extraction"]["datasets"]


def test_cypher_export_contains_constraints_and_merges():
    engine = KnowledgeGraphEngine()
    engine.load_seed_corpus()
    script = engine.export_cypher_script()
    assert "CREATE CONSTRAINT paper_id" in script
    assert "MERGE (n:Paper" in script
    assert "SIMILAR_TO" in script


# ---------------------------------------------------------------------------
# Cypher Safety Guard & NL-to-Cypher Engine Tests
# ---------------------------------------------------------------------------

def test_cypher_safety_guard_blocks_mutations():
    dangerous_queries = [
        "MATCH (p:Paper) DETACH DELETE p",
        "CREATE (n:Paper {id: 'hack'}) RETURN n",
        "MATCH (p:Paper) SET p.title = 'corrupted'",
        "MERGE (x:Method {name: 'evil'})",
        "DROP CONSTRAINT paper_id",
        "CALL dbms.security.listUsers()",
    ]
    for q in dangerous_queries:
        check = validate_cypher_safety(q)
        assert check.is_safe is False, f"Expected query to be blocked: {q}"
        assert len(check.violations) >= 1


def test_cypher_safety_guard_allows_readonly_queries():
    safe_query = (
        "MATCH (m:Method)<-[:USES]-(p:Paper)-[:ADDRESSES]->(c:Concept) "
        "WHERE toLower(c.name) CONTAINS 'traffic prediction' "
        "RETURN m.name, p.title LIMIT 15"
    )
    check = validate_cypher_safety(safe_query)
    assert check.is_safe is True
    assert check.violations == []


@pytest.mark.anyio
async def test_nl_to_cypher_traffic_prediction_query():
    engine = KnowledgeGraphEngine()
    engine.load_seed_corpus()
    nl = NLToCypherEngine(engine)

    res = await nl.ask("Which methods are used for traffic prediction?", use_llm=False)
    assert res["ok"] is True
    assert res["safety"]["is_safe"] is True
    assert "MATCH" in res["cypher"]
    assert len(res["records"]) >= 4
    assert len(res["linked_papers"]) >= 4
    assert len(res["highlight_node_ids"]) >= 5


def test_reconstruct_openalex_abstract():
    inv = {"Graph": [0], "neural": [1], "networks": [2], "excel.": [3]}
    assert reconstruct_abstract(inv) == "Graph neural networks excel."


# ---------------------------------------------------------------------------
# FastAPI Endpoint Integration Tests
# ---------------------------------------------------------------------------

def test_fastapi_endpoints():
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_graph = client.get("/api/graph?entity_types=Paper,Method&similarity_threshold=0.25")
    assert r_graph.status_code == 200
    gdata = r_graph.json()
    assert len(gdata["nodes"]) > 20
    assert all(n["type"] in ("Paper", "Method") for n in gdata["nodes"])

    r_ask = client.post("/api/ask", json={"question": "Which datasets evaluate traffic prediction?"})
    assert r_ask.status_code == 200
    adata = r_ask.json()
    assert adata["ok"] is True
    assert any(rec.get("dataset") == "METR-LA" for rec in adata["records"])

    r_block = client.post("/api/cypher", json={"cypher": "MATCH (n) DETACH DELETE n"})
    assert r_block.status_code == 200
    bdata = r_block.json()
    assert bdata["ok"] is False
    assert bdata["safety"]["is_safe"] is False

    r_node = client.get("/api/node/paper:dcrnn-2018")
    assert r_node.status_code == 200
    assert r_node.json()["node"]["type"] == "Paper"

    r_analytics = client.get("/api/analytics")
    assert r_analytics.status_code == 200
    assert len(r_analytics.json()["top_methods"]) > 0

    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "GraphScholar AI" in r_index.text
