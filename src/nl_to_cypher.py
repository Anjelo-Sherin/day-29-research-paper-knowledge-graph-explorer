"""
GraphScholar AI — Schema-Aware NL-to-Cypher Translator, Safety Guard & Local Executor
Translates natural-language research questions into read-only Cypher queries using
optional Google Gemini API or a deterministic schema-aware fallback, enforces strict
read-only safety validation, and executes Cypher queries against Neo4j or NetworkX.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.graph_engine import KnowledgeGraphEngine
from src.nlp_extractor import (
    CONCEPT_TAXONOMY,
    DATASET_TAXONOMY,
    METHOD_TAXONOMY,
    normalize_entity_mention,
)

# ---------------------------------------------------------------------------
# Graph Schema Specification (injected into LLM prompts & UI Schema Inspector)
# ---------------------------------------------------------------------------

GRAPH_SCHEMA_TEXT = """
Node Labels & Properties:
- (:Paper {id, title, year, venue, category, citations, abstract})
- (:Author {id, name})
- (:Method {id, name})
- (:Concept {id, name})
- (:Dataset {id, name})

Relationship Types:
- (:Author)-[:AUTHORED]->(:Paper)
- (:Paper)-[:USES]->(:Method)
- (:Paper)-[:EVALUATED_ON]->(:Dataset)
- (:Paper)-[:ADDRESSES]->(:Concept)
- (:Paper)-[:CITES]->(:Paper)
- (:Paper)-[:SIMILAR_TO {score}]->(:Paper)
""".strip()

# Disallowed write/mutation/admin keywords in Cypher
FORBIDDEN_CYPHER_PATTERNS = [
    (r"\bCREATE\b", "CREATE (write operation blocked)"),
    (r"\bMERGE\b", "MERGE (write operation blocked)"),
    (r"\bDELETE\b", "DELETE (destructive operation blocked)"),
    (r"\bDETACH\b", "DETACH DELETE (destructive operation blocked)"),
    (r"\bSET\b", "SET (property mutation blocked)"),
    (r"\bREMOVE\b", "REMOVE (property removal blocked)"),
    (r"\bDROP\b", "DROP (schema destruction blocked)"),
    (r"\bFOREACH\b", "FOREACH (write iteration blocked)"),
    (r"\bLOAD\s+CSV\b", "LOAD CSV (external file ingestion blocked)"),
    (r"\bCALL\s+dbms\b", "CALL dbms.* (admin procedure blocked)"),
    (r"\bCALL\s+apoc\.periodic\b", "CALL apoc.periodic.* (batch mutation blocked)"),
]


@dataclass
class SafetyCheckResult:
    is_safe: bool
    violations: List[str] = field(default_factory=list)


def validate_cypher_safety(cypher: str) -> SafetyCheckResult:
    """Enforce read-only safety validation before executing any Cypher query."""
    if not cypher or not cypher.strip():
        return SafetyCheckResult(is_safe=False, violations=["Empty Cypher query."])

    # Strip single-line comments and string literals before scanning keywords
    stripped = re.sub(r"//[^\n]*", " ", cypher)
    stripped = re.sub(r"'[^']*'", "''", stripped)
    stripped = re.sub(r'"[^"]*"', '""', stripped)

    violations = []
    for pattern, reason in FORBIDDEN_CYPHER_PATTERNS:
        if re.search(pattern, stripped, flags=re.IGNORECASE):
            violations.append(reason)

    if not re.search(r"\b(MATCH|OPTIONAL\s+MATCH|RETURN)\b", stripped, flags=re.IGNORECASE):
        violations.append("Query must contain a read-only MATCH / RETURN clause.")

    return SafetyCheckResult(is_safe=len(violations) == 0, violations=violations)


# ---------------------------------------------------------------------------
# NL-to-Cypher Translation (Gemini LLM + Schema-Aware Local Compiler)
# ---------------------------------------------------------------------------

class NLToCypherEngine:
    """Translates natural language into validated Cypher and executes it safely."""

    def __init__(
        self,
        graph_engine: KnowledgeGraphEngine,
        neo4j_adapter=None,
        gemini_api_key: str = GEMINI_API_KEY,
    ):
        self.graph_engine = graph_engine
        self.neo4j_adapter = neo4j_adapter
        self.gemini_api_key = gemini_api_key

    def set_gemini_key(self, key: str) -> None:
        self.gemini_api_key = key.strip()

    async def ask(
        self,
        question: str,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """Full NL → Cypher → Safety Validation → Execution → Answer pipeline."""
        q = question.strip()
        if not q:
            return {"error": "Please enter a question to explore the knowledge graph."}

        engine_used = "local_schema_compiler"
        cypher = ""
        intent_meta: Dict[str, Any] = {}

        if use_llm and self.gemini_api_key:
            llm_cypher = await self._translate_with_gemini(q)
            if llm_cypher:
                check = validate_cypher_safety(llm_cypher)
                if check.is_safe:
                    cypher = llm_cypher
                    engine_used = f"gemini ({GEMINI_MODEL})"

        if not cypher:
            cypher, intent_meta = self._compile_local_cypher(q)

        return self.execute_cypher(
            cypher=cypher,
            original_question=q,
            translator_mode=engine_used,
            intent_meta=intent_meta,
        )

    def execute_cypher(
        self,
        cypher: str,
        original_question: str = "",
        translator_mode: str = "direct_cypher",
        intent_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Validate safety and run Cypher against live Neo4j or the local NetworkX executor."""
        safety = validate_cypher_safety(cypher)
        if not safety.is_safe:
            return {
                "ok": False,
                "question": original_question,
                "cypher": cypher,
                "translator": translator_mode,
                "safety": {
                    "is_safe": False,
                    "violations": safety.violations,
                },
                "answer": "Query blocked by Read-Only Cypher Safety Guard.",
                "records": [],
                "highlight_node_ids": [],
                "highlight_edge_ids": [],
                "linked_papers": [],
            }

        # Try live Neo4j if connected
        backend_used = "local_networkx"
        neo4j_records = None
        if self.neo4j_adapter is not None and self.neo4j_adapter.connected:
            try:
                neo4j_records = self.neo4j_adapter.execute_read_cypher(cypher)
                backend_used = "neo4j_live"
            except Exception:
                neo4j_records = None

        # Always compute local subgraph highlighting & structured paper cards
        local_result = self._execute_local_cypher(cypher, intent_meta or {})
        records = neo4j_records if neo4j_records is not None else local_result["records"]

        return {
            "ok": True,
            "question": original_question,
            "cypher": cypher.strip(),
            "translator": translator_mode,
            "backend": backend_used,
            "safety": {"is_safe": True, "violations": []},
            "answer": local_result["answer"],
            "records": records[:30],
            "highlight_node_ids": local_result["highlight_node_ids"],
            "highlight_edge_ids": local_result["highlight_edge_ids"],
            "linked_papers": local_result["linked_papers"][:12],
        }

    # ------------------------------------------------------------------
    # Optional Gemini API Schema-Aware Prompting
    # ------------------------------------------------------------------

    async def _translate_with_gemini(self, question: str) -> Optional[str]:
        prompt = (
            "You are a Neo4j Cypher expert. Convert the user's research question into a SINGLE "
            "read-only Cypher query strictly following this schema.\n\n"
            f"{GRAPH_SCHEMA_TEXT}\n\n"
            "Rules:\n"
            "1. Output ONLY raw Cypher without markdown fences or explanation.\n"
            "2. NEVER use CREATE, MERGE, DELETE, SET, REMOVE, or DROP.\n"
            "3. Use case-insensitive matching via toLower(...) CONTAINS '...' when matching names/titles.\n"
            "4. Always include a sensible LIMIT (<= 25).\n\n"
            f"Question: {question}\nCypher:"
        )
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:generateContent?key={self.gemini_api_key}"
        )
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                )
                if resp.status_code != 200:
                    return None
                data = resp.json()
                text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                # Strip markdown fences if model included them
                text = re.sub(r"^```(?:cypher)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
                return text.strip() or None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Local Schema-Aware NL → Cypher Compiler
    # ------------------------------------------------------------------

    def _find_mentioned_entity(self, question: str) -> Tuple[Optional[str], Optional[str]]:
        """Detect known Concept, Method, Dataset, Paper, or Author mentioned in the question."""
        ql = question.lower()

        # Check Datasets, Concepts, Methods by longest alias match
        candidates: List[Tuple[int, str, str]] = []
        for etype, tax in [
            ("Dataset", DATASET_TAXONOMY),
            ("Concept", CONCEPT_TAXONOMY),
            ("Method", METHOD_TAXONOMY),
        ]:
            for canonical, aliases in tax.items():
                for term in [canonical.lower()] + aliases:
                    if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", ql):
                        candidates.append((len(term), etype, canonical))

        # Also check existing graph nodes (Papers, Authors, custom Concepts/Methods)
        for nid, d in self.graph_engine.graph.nodes(data=True):
            label = d.get("label", "")
            short = d.get("short_label", "").rstrip("…")
            etype = d.get("type", "")
            for probe in [label, short]:
                if len(probe) >= 4 and probe.lower() in ql:
                    candidates.append((len(probe) + 2, etype, label))

        if not candidates:
            return None, None
        candidates.sort(key=lambda x: x[0], reverse=True)
        _, best_type, best_name = candidates[0]
        return best_type, best_name

    def _compile_local_cypher(self, question: str) -> Tuple[str, Dict[str, Any]]:
        ql = question.lower()
        ent_type, ent_name = self._find_mentioned_entity(question)
        safe_ent = (ent_name or "").replace("'", "\\'")

        # 1. Which methods are used for <Concept / Dataset>?
        if any(k in ql for k in ["which method", "what method", "methods used", "methods are used", "techniques for", "models for"]):
            if ent_type == "Concept" and ent_name:
                cypher = (
                    f"MATCH (m:Method)<-[:USES]-(p:Paper)-[:ADDRESSES]->(c:Concept)\n"
                    f"WHERE toLower(c.name) CONTAINS '{safe_ent.lower()}'\n"
                    f"RETURN m.name AS method, COUNT(DISTINCT p) AS papers, COLLECT(p.title) AS linked_papers\n"
                    f"ORDER BY papers DESC LIMIT 15"
                )
                return cypher, {"pattern": "methods_for_concept", "target": ent_name}
            if ent_type == "Dataset" and ent_name:
                cypher = (
                    f"MATCH (m:Method)<-[:USES]-(p:Paper)-[:EVALUATED_ON]->(d:Dataset)\n"
                    f"WHERE toLower(d.name) CONTAINS '{safe_ent.lower()}'\n"
                    f"RETURN m.name AS method, COUNT(DISTINCT p) AS papers, COLLECT(p.title) AS linked_papers\n"
                    f"ORDER BY papers DESC LIMIT 15"
                )
                return cypher, {"pattern": "methods_for_dataset", "target": ent_name}

        # 2. Which datasets evaluate <Concept / Method>?
        if any(k in ql for k in ["which dataset", "what dataset", "datasets used", "benchmarks for", "evaluated on"]):
            if ent_type == "Concept" and ent_name:
                cypher = (
                    f"MATCH (d:Dataset)<-[:EVALUATED_ON]-(p:Paper)-[:ADDRESSES]->(c:Concept)\n"
                    f"WHERE toLower(c.name) CONTAINS '{safe_ent.lower()}'\n"
                    f"RETURN d.name AS dataset, COUNT(DISTINCT p) AS papers, COLLECT(p.title) AS linked_papers\n"
                    f"ORDER BY papers DESC LIMIT 15"
                )
                return cypher, {"pattern": "datasets_for_concept", "target": ent_name}
            if ent_type == "Method" and ent_name:
                cypher = (
                    f"MATCH (d:Dataset)<-[:EVALUATED_ON]-(p:Paper)-[:USES]->(m:Method)\n"
                    f"WHERE toLower(m.name) CONTAINS '{safe_ent.lower()}'\n"
                    f"RETURN d.name AS dataset, COUNT(DISTINCT p) AS papers, COLLECT(p.title) AS linked_papers\n"
                    f"ORDER BY papers DESC LIMIT 15"
                )
                return cypher, {"pattern": "datasets_for_method", "target": ent_name}

        # 3. Papers citing <Paper>
        if any(k in ql for k in ["citing", "cite ", "cites", "citations of", "built on"]):
            target = ent_name or self._extract_quoted_or_tail(question)
            st = target.replace("'", "\\'").lower()
            cypher = (
                f"MATCH (citing:Paper)-[:CITES]->(target:Paper)\n"
                f"WHERE toLower(target.title) CONTAINS '{st}'\n"
                f"RETURN citing.title AS paper, citing.year AS year, citing.venue AS venue, target.title AS cited_paper\n"
                f"ORDER BY citing.year DESC LIMIT 20"
            )
            return cypher, {"pattern": "papers_citing", "target": target}

        # 4. Papers similar to <Paper>
        if any(k in ql for k in ["similar to", "related to", "like "]):
            target = ent_name or self._extract_quoted_or_tail(question)
            st = target.replace("'", "\\'").lower()
            cypher = (
                f"MATCH (p1:Paper)-[r:SIMILAR_TO]-(p2:Paper)\n"
                f"WHERE toLower(p1.title) CONTAINS '{st}'\n"
                f"RETURN p2.title AS similar_paper, p2.year AS year, r.score AS similarity\n"
                f"ORDER BY r.score DESC LIMIT 15"
            )
            return cypher, {"pattern": "similar_papers", "target": target}

        # 5. Authors who worked on <Concept / Method / Dataset>
        if any(k in ql for k in ["who wrote", "which author", "authors working", "authors who", "researchers in", "authors on"]):
            if ent_type == "Method" and ent_name:
                cypher = (
                    f"MATCH (a:Author)-[:AUTHORED]->(p:Paper)-[:USES]->(m:Method)\n"
                    f"WHERE toLower(m.name) CONTAINS '{safe_ent.lower()}'\n"
                    f"RETURN a.name AS author, COUNT(DISTINCT p) AS papers, COLLECT(p.title) AS linked_papers\n"
                    f"ORDER BY papers DESC LIMIT 15"
                )
                return cypher, {"pattern": "authors_for_method", "target": ent_name}
            if ent_type == "Concept" and ent_name:
                cypher = (
                    f"MATCH (a:Author)-[:AUTHORED]->(p:Paper)-[:ADDRESSES]->(c:Concept)\n"
                    f"WHERE toLower(c.name) CONTAINS '{safe_ent.lower()}'\n"
                    f"RETURN a.name AS author, COUNT(DISTINCT p) AS papers, COLLECT(p.title) AS linked_papers\n"
                    f"ORDER BY papers DESC LIMIT 15"
                )
                return cypher, {"pattern": "authors_for_concept", "target": ent_name}

        # 6. Top / most influential / most cited papers
        if any(k in ql for k in ["most cited", "most influential", "top papers", "highest cited", "seminal"]):
            cypher = (
                "MATCH (p:Paper)\n"
                "RETURN p.title AS paper, p.year AS year, p.venue AS venue, p.citations AS citations\n"
                "ORDER BY p.citations DESC LIMIT 12"
            )
            return cypher, {"pattern": "top_papers"}

        # 7. Year filter (e.g. "papers after 2021" or "papers from 2023")
        yr_match = re.search(r"\b(20\d{2})\b", ql)
        if yr_match and any(k in ql for k in ["after", "since", "from", "newer", "recent", "published in"]):
            yr = int(yr_match.group(1))
            op = ">=" if any(k in ql for k in ["after", "since", "newer", "from"]) else "="
            cypher = (
                f"MATCH (p:Paper)\n"
                f"WHERE p.year {op} {yr}\n"
                f"RETURN p.title AS paper, p.year AS year, p.venue AS venue, p.category AS category\n"
                f"ORDER BY p.year DESC LIMIT 20"
            )
            return cypher, {"pattern": "papers_by_year", "year": yr, "op": op}

        # 8. Direct entity exploration if a known entity was detected
        if ent_type == "Concept" and ent_name:
            cypher = (
                f"MATCH (p:Paper)-[:ADDRESSES]->(c:Concept)\n"
                f"WHERE toLower(c.name) CONTAINS '{safe_ent.lower()}'\n"
                f"RETURN p.title AS paper, p.year AS year, p.venue AS venue, c.name AS concept\n"
                f"ORDER BY p.year DESC LIMIT 15"
            )
            return cypher, {"pattern": "papers_for_concept", "target": ent_name}

        if ent_type == "Method" and ent_name:
            cypher = (
                f"MATCH (p:Paper)-[:USES]->(m:Method)\n"
                f"WHERE toLower(m.name) CONTAINS '{safe_ent.lower()}'\n"
                f"RETURN p.title AS paper, p.year AS year, p.venue AS venue, m.name AS method\n"
                f"ORDER BY p.year DESC LIMIT 15"
            )
            return cypher, {"pattern": "papers_for_method", "target": ent_name}

        if ent_type == "Dataset" and ent_name:
            cypher = (
                f"MATCH (p:Paper)-[:EVALUATED_ON]->(d:Dataset)\n"
                f"WHERE toLower(d.name) CONTAINS '{safe_ent.lower()}'\n"
                f"RETURN p.title AS paper, p.year AS year, p.venue AS venue, d.name AS dataset\n"
                f"ORDER BY p.year DESC LIMIT 15"
            )
            return cypher, {"pattern": "papers_for_dataset", "target": ent_name}

        if ent_type == "Author" and ent_name:
            cypher = (
                f"MATCH (a:Author)-[:AUTHORED]->(p:Paper)\n"
                f"WHERE toLower(a.name) CONTAINS '{safe_ent.lower()}'\n"
                f"RETURN a.name AS author, p.title AS paper, p.year AS year, p.venue AS venue\n"
                f"ORDER BY p.year DESC LIMIT 15"
            )
            return cypher, {"pattern": "papers_by_author", "target": ent_name}

        # 9. Semantic Embedding Fallback
        sem_hits = self.graph_engine.embedding_engine.semantic_search(question, top_k=8)
        hit_ids = [pid for pid, _ in sem_hits]
        if hit_ids:
            id_list = ", ".join(f"'{pid}'" for pid in hit_ids)
            cypher = (
                f"MATCH (p:Paper)-[:USES]->(m:Method)\n"
                f"WHERE p.id IN [{id_list}]\n"
                f"RETURN p.title AS paper, p.year AS year, COLLECT(m.name) AS methods\n"
                f"LIMIT 10"
            )
            return cypher, {"pattern": "semantic_fallback", "hits": sem_hits}

        cypher = (
            "MATCH (p:Paper)\n"
            "RETURN p.title AS paper, p.year AS year, p.venue AS venue\n"
            "ORDER BY p.citations DESC LIMIT 10"
        )
        return cypher, {"pattern": "top_papers"}

    @staticmethod
    def _extract_quoted_or_tail(question: str) -> str:
        m = re.search(r"['\"]([^'\"]+)['\"]", question)
        if m:
            return m.group(1)
        words = re.sub(r"[?!.]", "", question).split()
        return " ".join(words[-3:]) if len(words) >= 3 else question

    # ------------------------------------------------------------------
    # Local Cypher Query Evaluator (runs on NetworkX MultiDiGraph)
    # ------------------------------------------------------------------

    def _execute_local_cypher(
        self,
        cypher: str,
        intent_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        g = self.graph_engine.graph
        pattern = intent_meta.get("pattern")

        # If compiled from NL with known intent, evaluate cleanly
        if pattern:
            return self._eval_structured_intent(pattern, intent_meta)

        # Otherwise parse raw user-authored Cypher!
        return self._eval_generic_cypher(cypher)

    def _eval_structured_intent(
        self,
        pattern: str,
        meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        g = self.graph_engine.graph
        target = (meta.get("target") or "").lower()
        records: List[Dict[str, Any]] = []
        hi_nodes = set()
        hi_edges = set()
        paper_ids = set()

        def _paper_card(pid: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            p = self.graph_engine.papers[pid]
            card = {
                "id": pid,
                "title": p["title"],
                "year": p["year"],
                "venue": p["venue"],
                "category": p["category"],
                "citations_count": p["citations_count"],
                "authors": p["authors"][:4],
                "methods": p.get("methods", []),
                "datasets": p.get("datasets", []),
                "url": p.get("url", ""),
            }
            if extra:
                card.update(extra)
            return card

        if pattern == "methods_for_concept":
            method_papers: Dict[str, List[str]] = defaultdict(list)
            for nid, d in g.nodes(data=True):
                if d.get("type") == "Concept" and target in d.get("label", "").lower():
                    hi_nodes.add(nid)
                    for pid, _, ed in g.in_edges(nid, data=True):
                        if ed.get("type") == "ADDRESSES":
                            hi_nodes.add(pid)
                            hi_edges.add(f"{pid}__ADDRESSES__{nid}")
                            paper_ids.add(pid)
                            for _, mid, med in g.out_edges(pid, data=True):
                                if med.get("type") == "USES":
                                    hi_nodes.add(mid)
                                    hi_edges.add(f"{pid}__USES__{mid}")
                                    method_papers[g.nodes[mid]["label"]].append(g.nodes[pid]["label"])
            for mname, ptitles in sorted(method_papers.items(), key=lambda x: len(x[1]), reverse=True):
                records.append({"method": mname, "papers": len(set(ptitles)), "linked_papers": sorted(set(ptitles))})
            top_names = ", ".join(r["method"] for r in records[:5])
            answer = (
                f"Found {len(records)} methods across {len(paper_ids)} papers addressing {meta.get('target')}: {top_names}."
                if records else f"No methods found linked to concept '{meta.get('target')}'."
            )

        elif pattern == "methods_for_dataset":
            method_papers = defaultdict(list)
            for nid, d in g.nodes(data=True):
                if d.get("type") == "Dataset" and target in d.get("label", "").lower():
                    hi_nodes.add(nid)
                    for pid, _, ed in g.in_edges(nid, data=True):
                        if ed.get("type") == "EVALUATED_ON":
                            hi_nodes.add(pid)
                            hi_edges.add(f"{pid}__EVALUATED_ON__{nid}")
                            paper_ids.add(pid)
                            for _, mid, med in g.out_edges(pid, data=True):
                                if med.get("type") == "USES":
                                    hi_nodes.add(mid)
                                    hi_edges.add(f"{pid}__USES__{mid}")
                                    method_papers[g.nodes[mid]["label"]].append(g.nodes[pid]["label"])
            for mname, ptitles in sorted(method_papers.items(), key=lambda x: len(x[1]), reverse=True):
                records.append({"method": mname, "papers": len(set(ptitles)), "linked_papers": sorted(set(ptitles))})
            answer = f"Found {len(records)} methods evaluated on {meta.get('target')} across {len(paper_ids)} papers."

        elif pattern in ("datasets_for_concept", "datasets_for_method"):
            src_type = "Concept" if pattern == "datasets_for_concept" else "Method"
            src_rel = "ADDRESSES" if src_type == "Concept" else "USES"
            ds_papers: Dict[str, List[str]] = defaultdict(list)
            for nid, d in g.nodes(data=True):
                if d.get("type") == src_type and target in d.get("label", "").lower():
                    hi_nodes.add(nid)
                    for pid, _, ed in g.in_edges(nid, data=True):
                        if ed.get("type") == src_rel:
                            hi_nodes.add(pid)
                            hi_edges.add(f"{pid}__{src_rel}__{nid}")
                            paper_ids.add(pid)
                            for _, did, ded in g.out_edges(pid, data=True):
                                if ded.get("type") == "EVALUATED_ON":
                                    hi_nodes.add(did)
                                    hi_edges.add(f"{pid}__EVALUATED_ON__{did}")
                                    ds_papers[g.nodes[did]["label"]].append(g.nodes[pid]["label"])
            for dname, ptitles in sorted(ds_papers.items(), key=lambda x: len(x[1]), reverse=True):
                records.append({"dataset": dname, "papers": len(set(ptitles)), "linked_papers": sorted(set(ptitles))})
            top_ds = ", ".join(r["dataset"] for r in records[:5])
            answer = (
                f"Found {len(records)} benchmark datasets for {meta.get('target')}: {top_ds}."
                if records else f"No benchmark datasets linked to {meta.get('target')}."
            )

        elif pattern == "papers_citing":
            for nid, d in g.nodes(data=True):
                if d.get("type") == "Paper" and target in d.get("label", "").lower():
                    hi_nodes.add(nid)
                    paper_ids.add(nid)
                    for citing_id, _, ed in g.in_edges(nid, data=True):
                        if ed.get("type") == "CITES":
                            hi_nodes.add(citing_id)
                            hi_edges.add(f"{citing_id}__CITES__{nid}")
                            paper_ids.add(citing_id)
                            cd = g.nodes[citing_id]
                            records.append({
                                "paper": cd["label"],
                                "year": cd.get("year"),
                                "venue": cd.get("venue"),
                                "cited_paper": d["label"],
                            })
            records.sort(key=lambda r: r.get("year") or 0, reverse=True)
            answer = (
                f"Found {len(records)} papers in the knowledge graph citing '{meta.get('target')}'."
                if records else f"No papers in the current corpus directly cite '{meta.get('target')}'."
            )

        elif pattern == "similar_papers":
            for nid, d in g.nodes(data=True):
                if d.get("type") == "Paper" and target in d.get("label", "").lower():
                    hi_nodes.add(nid)
                    paper_ids.add(nid)
                    # Undirected check for SIMILAR_TO
                    for _, other, ed in g.out_edges(nid, data=True):
                        if ed.get("type") == "SIMILAR_TO":
                            hi_nodes.add(other)
                            hi_edges.add(f"{nid}__SIMILAR_TO__{other}")
                            paper_ids.add(other)
                            od = g.nodes[other]
                            records.append({"similar_paper": od["label"], "year": od.get("year"), "similarity": ed.get("score")})
                    for other, _, ed in g.in_edges(nid, data=True):
                        if ed.get("type") == "SIMILAR_TO":
                            hi_nodes.add(other)
                            hi_edges.add(f"{other}__SIMILAR_TO__{nid}")
                            paper_ids.add(other)
                            od = g.nodes[other]
                            records.append({"similar_paper": od["label"], "year": od.get("year"), "similarity": ed.get("score")})
            records.sort(key=lambda r: r.get("similarity") or 0.0, reverse=True)
            answer = (
                f"Found {len(records)} semantically similar papers connected via embedding cosine similarity."
                if records else f"No SIMILAR_TO neighbors found above threshold for '{meta.get('target')}'."
            )

        elif pattern in ("authors_for_method", "authors_for_concept"):
            src_type = "Method" if pattern == "authors_for_method" else "Concept"
            src_rel = "USES" if src_type == "Method" else "ADDRESSES"
            author_papers: Dict[str, List[str]] = defaultdict(list)
            for nid, d in g.nodes(data=True):
                if d.get("type") == src_type and target in d.get("label", "").lower():
                    hi_nodes.add(nid)
                    for pid, _, ed in g.in_edges(nid, data=True):
                        if ed.get("type") == src_rel:
                            hi_nodes.add(pid)
                            hi_edges.add(f"{pid}__{src_rel}__{nid}")
                            paper_ids.add(pid)
                            for aid, _, aed in g.in_edges(pid, data=True):
                                if aed.get("type") == "AUTHORED":
                                    hi_nodes.add(aid)
                                    hi_edges.add(f"{aid}__AUTHORED__{pid}")
                                    author_papers[g.nodes[aid]["label"]].append(g.nodes[pid]["label"])
            for aname, ptitles in sorted(author_papers.items(), key=lambda x: len(x[1]), reverse=True)[:15]:
                records.append({"author": aname, "papers": len(set(ptitles)), "linked_papers": sorted(set(ptitles))})
            answer = f"Found {len(author_papers)} researchers associated with {meta.get('target')} across {len(paper_ids)} papers."

        elif pattern == "papers_by_year":
            yr = meta["year"]
            op = meta["op"]
            for pid, p in self.graph_engine.papers.items():
                if (op == ">=" and p["year"] >= yr) or (op == "=" and p["year"] == yr):
                    hi_nodes.add(pid)
                    paper_ids.add(pid)
                    records.append({
                        "paper": p["title"],
                        "year": p["year"],
                        "venue": p["venue"],
                        "category": p["category"],
                    })
            records.sort(key=lambda r: r["year"], reverse=True)
            answer = f"Found {len(records)} research papers matching year {op} {yr}."

        elif pattern in ("papers_for_concept", "papers_for_method", "papers_for_dataset", "papers_by_author"):
            mapping = {
                "papers_for_concept": ("Concept", "ADDRESSES", "in"),
                "papers_for_method": ("Method", "USES", "in"),
                "papers_for_dataset": ("Dataset", "EVALUATED_ON", "in"),
                "papers_by_author": ("Author", "AUTHORED", "out"),
            }
            etype, rel, direction = mapping[pattern]
            for nid, d in g.nodes(data=True):
                if d.get("type") == etype and target in d.get("label", "").lower():
                    hi_nodes.add(nid)
                    edges_iter = g.in_edges(nid, data=True) if direction == "in" else g.out_edges(nid, data=True)
                    for u, v, ed in edges_iter:
                        if ed.get("type") == rel:
                            pid = u if direction == "in" else v
                            hi_nodes.add(pid)
                            hi_edges.add(f"{u}__{rel}__{v}")
                            paper_ids.add(pid)
                            pd_node = g.nodes[pid]
                            records.append({
                                "paper": pd_node["label"],
                                "year": pd_node.get("year"),
                                "venue": pd_node.get("venue"),
                                etype.lower(): d["label"],
                            })
            records.sort(key=lambda r: r.get("year") or 0, reverse=True)
            answer = f"Found {len(records)} papers linked to {etype} '{meta.get('target')}'."

        elif pattern == "semantic_fallback":
            for pid, score in meta.get("hits", []):
                hi_nodes.add(pid)
                paper_ids.add(pid)
                p = self.graph_engine.papers[pid]
                for _, mid, med in g.out_edges(pid, data=True):
                    if med.get("type") == "USES":
                        hi_nodes.add(mid)
                        hi_edges.add(f"{pid}__USES__{mid}")
                records.append({
                    "paper": p["title"],
                    "year": p["year"],
                    "semantic_score": score,
                    "methods": p.get("methods", []),
                })
            answer = f"Ranked {len(records)} semantically closest papers and highlighted their extracted methods in the knowledge graph."

        else:  # top_papers
            sorted_p = sorted(self.graph_engine.papers.values(), key=lambda x: x.get("citations_count", 0), reverse=True)[:12]
            for p in sorted_p:
                hi_nodes.add(p["id"])
                paper_ids.add(p["id"])
                records.append({
                    "paper": p["title"],
                    "year": p["year"],
                    "venue": p["venue"],
                    "citations": p["citations_count"],
                })
            answer = f"Showing the top {len(records)} most cited papers in the knowledge graph."

        linked_papers = sorted(
            [_paper_card(pid) for pid in paper_ids if pid in self.graph_engine.papers],
            key=lambda c: c.get("citations_count", 0),
            reverse=True,
        )
        return {
            "answer": answer,
            "records": records,
            "highlight_node_ids": sorted(hi_nodes),
            "highlight_edge_ids": sorted(hi_edges),
            "linked_papers": linked_papers,
        }

    def _eval_generic_cypher(self, cypher: str) -> Dict[str, Any]:
        """
        Lightweight local Cypher pattern evaluator for user-edited read-only Cypher queries.
        Supports:
          - MATCH (a:Label)
          - MATCH (a:Label)-[r:REL]->(b:Label)
          - MATCH (a:Label)<-[:REL]-(b:Label)-[:REL2]->(c:Label)
          - WHERE ... CONTAINS 'term' | = 'term' | >= num
          - LIMIT N
        """
        g = self.graph_engine.graph
        limit_m = re.search(r"\bLIMIT\s+(\d+)", cypher, flags=re.IGNORECASE)
        limit = int(limit_m.group(1)) if limit_m else 20

        # Extract filter terms from WHERE clause
        contains_filters = re.findall(
            r"(?:toLower\()?([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\)?\s+(?:CONTAINS|=)\s+'([^']+)'",
            cypher,
            flags=re.IGNORECASE,
        )
        year_filter = re.search(r"([a-zA-Z0-9_]+)\.year\s*(>=|<=|>|<|=)\s*(\d{4})", cypher, flags=re.IGNORECASE)

        # Match 2-hop pattern: (x:L1)<-[:R1]-(y:L2)-[:R2]->(z:L3) or forward chain
        two_hop = re.search(
            r"\((\w+):(\w+)\)\s*(<-|-)\[(?:\w+)?:(\w+)\](->|-)\s*\((\w+):(\w+)\)\s*(<-|-)\[(?:\w+)?:(\w+)\](->|-)\s*\((\w+):(\w+)\)",
            cypher,
        )
        one_hop = re.search(
            r"\((\w+):(\w+)\)\s*(<-|-)\[(?:\w+)?:(\w+)\](->|-)\s*\((\w+):(\w+)\)",
            cypher,
        )
        single_node = re.search(r"MATCH\s+\((\w+):(\w+)\)", cypher, flags=re.IGNORECASE)

        def _node_matches(var: str, nid: str) -> bool:
            nd = g.nodes[nid]
            for fvar, prop, val in contains_filters:
                if fvar == var:
                    actual = str(nd.get("label" if prop in ("name", "title") else prop, "")).lower()
                    if val.lower() not in actual:
                        return False
            if year_filter and year_filter.group(1) == var:
                op, yval = year_filter.group(2), int(year_filter.group(3))
                actual_y = int(nd.get("year") or 0)
                if op == ">=" and not (actual_y >= yval):
                    return False
                if op == "<=" and not (actual_y <= yval):
                    return False
                if op == ">" and not (actual_y > yval):
                    return False
                if op == "<" and not (actual_y < yval):
                    return False
                if op == "=" and not (actual_y == yval):
                    return False
            return True

        def _edge_pairs(u_type: str, left_arr: str, rel: str, right_arr: str, v_type: str):
            for u, v, ed in g.edges(data=True):
                if ed.get("type") != rel:
                    continue
                if right_arr == "->":
                    if g.nodes[u].get("type") == u_type and g.nodes[v].get("type") == v_type:
                        yield u, v, f"{u}__{rel}__{v}", ed
                elif left_arr == "<-":
                    if g.nodes[v].get("type") == u_type and g.nodes[u].get("type") == v_type:
                        yield v, u, f"{u}__{rel}__{v}", ed
                else:
                    # Undirected match
                    if g.nodes[u].get("type") == u_type and g.nodes[v].get("type") == v_type:
                        yield u, v, f"{u}__{rel}__{v}", ed
                    if g.nodes[v].get("type") == u_type and g.nodes[u].get("type") == v_type:
                        yield v, u, f"{u}__{rel}__{v}", ed

        records: List[Dict[str, Any]] = []
        hi_nodes = set()
        hi_edges = set()
        paper_ids = set()

        if two_hop:
            v1, l1, a1l, r1, a1r, v2, l2, a2l, r2, a2r, v3, l3 = two_hop.groups()
            first_map: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
            for n1, n2, eid1, _ in _edge_pairs(l1, a1l, r1, a1r, l2):
                if _node_matches(v1, n1) and _node_matches(v2, n2):
                    first_map[n2].append((n1, eid1))
            for n2, n3, eid2, _ in _edge_pairs(l2, a2l, r2, a2r, l3):
                if n2 in first_map and _node_matches(v3, n3):
                    for n1, eid1 in first_map[n2]:
                        hi_nodes.update([n1, n2, n3])
                        hi_edges.update([eid1, eid2])
                        for candidate in (n1, n2, n3):
                            if g.nodes[candidate].get("type") == "Paper":
                                paper_ids.add(candidate)
                        records.append({
                            l1.lower(): g.nodes[n1]["label"],
                            l2.lower(): g.nodes[n2]["label"],
                            l3.lower(): g.nodes[n3]["label"],
                        })
        elif one_hop:
            v1, l1, al, rel, ar, v2, l2 = one_hop.groups()
            for n1, n2, eid, ed in _edge_pairs(l1, al, rel, ar, l2):
                if _node_matches(v1, n1) and _node_matches(v2, n2):
                    hi_nodes.update([n1, n2])
                    hi_edges.add(eid)
                    for candidate in (n1, n2):
                        if g.nodes[candidate].get("type") == "Paper":
                            paper_ids.add(candidate)
                    rec = {
                        f"{v1}_{l1.lower()}": g.nodes[n1]["label"],
                        "relation": rel,
                        f"{v2}_{l2.lower()}": g.nodes[n2]["label"],
                    }
                    if ed.get("score") is not None:
                        rec["score"] = ed["score"]
                    records.append(rec)
        elif single_node:
            var, lbl = single_node.groups()
            for nid, d in g.nodes(data=True):
                if d.get("type") == lbl and _node_matches(var, nid):
                    hi_nodes.add(nid)
                    if lbl == "Paper":
                        paper_ids.add(nid)
                    rec = {"name": d["label"], "type": lbl}
                    if d.get("year"):
                        rec["year"] = d["year"]
                    if d.get("citations_count") is not None:
                        rec["citations"] = d["citations_count"]
                    records.append(rec)

        records = records[:limit]
        linked_papers = [
            {
                "id": pid,
                "title": self.graph_engine.papers[pid]["title"],
                "year": self.graph_engine.papers[pid]["year"],
                "venue": self.graph_engine.papers[pid]["venue"],
                "category": self.graph_engine.papers[pid]["category"],
                "citations_count": self.graph_engine.papers[pid]["citations_count"],
                "authors": self.graph_engine.papers[pid]["authors"][:4],
                "methods": self.graph_engine.papers[pid].get("methods", []),
                "datasets": self.graph_engine.papers[pid].get("datasets", []),
                "url": self.graph_engine.papers[pid].get("url", ""),
            }
            for pid in paper_ids
            if pid in self.graph_engine.papers
        ]
        answer = (
            f"Executed read-only Cypher query: matched {len(records)} records and highlighted {len(hi_nodes)} nodes on the graph."
            if records
            else "Query executed safely with 0 matching records. Try broadening your WHERE filter."
        )
        return {
            "answer": answer,
            "records": records,
            "highlight_node_ids": sorted(hi_nodes),
            "highlight_edge_ids": sorted(hi_edges),
            "linked_papers": linked_papers,
        }
