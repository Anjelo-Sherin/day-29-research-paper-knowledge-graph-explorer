"""
GraphScholar AI — Core Knowledge Graph Engine
Builds and manages the multi-relational academic knowledge graph using NetworkX,
computes PageRank, communities, shortest paths, ego-networks, co-occurrences,
and exports parameterized Neo4j Cypher scripts.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
from networkx.algorithms.community import greedy_modularity_communities

from src.config import (
    DEFAULT_SIMILARITY_THRESHOLD,
    ENTITY_COLORS,
    MAX_SIMILARITY_EDGES_PER_PAPER,
    PAGE_RANK_ALPHA,
    RELATION_COLORS,
    SEED_PAPERS_PATH,
)
from src.embeddings import SemanticEmbeddingEngine
from src.nlp_extractor import ExtractionResult, extract_entities


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return slug or "node"


def make_node_id(entity_type: str, name: str) -> str:
    return f"{entity_type.lower()}:{_slugify(name)}"


class KnowledgeGraphEngine:
    """In-memory multi-relational research knowledge graph with analytics & live ingestion."""

    def __init__(self, similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD):
        self.graph = nx.MultiDiGraph()
        self.papers: Dict[str, Dict[str, Any]] = {}
        self.similarity_threshold = similarity_threshold
        self.embedding_engine = SemanticEmbeddingEngine()
        self.resolution_log: List[Dict[str, Any]] = []
        self.pagerank_scores: Dict[str, float] = {}
        self.communities: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Loading & Ingestion
    # ------------------------------------------------------------------

    def load_seed_corpus(self, path: Path = SEED_PAPERS_PATH) -> int:
        """Load seed papers JSON and construct the full knowledge graph."""
        with open(path, "r", encoding="utf-8") as fh:
            raw_papers = json.load(fh)

        self.graph.clear()
        self.papers.clear()
        self.resolution_log.clear()

        for raw in raw_papers:
            self._ingest_paper_record(raw, rebuild_similarity=False)

        # Second pass: add CITES edges now that all paper nodes exist
        self._link_citations()
        # Third pass: build semantic embeddings + SIMILAR_TO edges + graph analytics
        self.rebuild_embeddings_and_analytics()
        return len(self.papers)

    def ingest_paper(
        self,
        title: str,
        abstract: str,
        authors: List[str],
        year: int = 2024,
        venue: str = "arXiv",
        category: str = "User Ingested",
        url: str = "",
        arxiv_id: str = "",
        citations_count: int = 0,
        references: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Ingest a single new paper, extract entities, update embeddings & graph."""
        paper_id = f"paper:{_slugify(title)[:48]}-{year}"
        if paper_id in self.papers:
            suffix = 2
            while f"{paper_id}-{suffix}" in self.papers:
                suffix += 1
            paper_id = f"{paper_id}-{suffix}"

        record = {
            "id": paper_id,
            "arxiv_id": arxiv_id or f"custom-{year}",
            "title": title.strip(),
            "authors": [a.strip() for a in authors if a.strip()] or ["Unknown Author"],
            "year": int(year),
            "venue": venue.strip() or "Preprint",
            "category": category.strip() or "Research",
            "citations_count": int(citations_count),
            "url": url.strip(),
            "references": references or [],
            "abstract": abstract.strip(),
        }
        extraction = self._ingest_paper_record(record, rebuild_similarity=False)
        self._link_citations()
        self.rebuild_embeddings_and_analytics()
        return {
            "paper": self.papers[paper_id],
            "extraction": {
                "methods": extraction.methods,
                "concepts": extraction.concepts,
                "datasets": extraction.datasets,
                "keyphrases": extraction.keyphrases,
                "resolutions": extraction.resolutions,
            },
        }

    def _ingest_paper_record(
        self,
        raw: Dict[str, Any],
        rebuild_similarity: bool = False,
    ) -> ExtractionResult:
        paper_id = raw["id"]
        extraction = extract_entities(
            title=raw.get("title", ""),
            abstract=raw.get("abstract", ""),
            category=raw.get("category", ""),
        )

        enriched = dict(raw)
        enriched["methods"] = extraction.methods
        enriched["concepts"] = extraction.concepts
        enriched["datasets"] = extraction.datasets
        enriched["keyphrases"] = extraction.keyphrases
        self.papers[paper_id] = enriched

        # Record entity resolutions for audit table
        for res in extraction.resolutions:
            self.resolution_log.append({
                "paper_id": paper_id,
                "paper_title": raw["title"],
                **res,
            })

        # Add Paper node
        self.graph.add_node(
            paper_id,
            id=paper_id,
            label=raw["title"],
            short_label=self._shorten_title(raw["title"]),
            type="Paper",
            color=ENTITY_COLORS["Paper"],
            year=raw.get("year", 2024),
            venue=raw.get("venue", "arXiv"),
            category=raw.get("category", "Research"),
            arxiv_id=raw.get("arxiv_id", ""),
            citations_count=raw.get("citations_count", 0),
            url=raw.get("url", ""),
            abstract=raw.get("abstract", ""),
            keyphrases=extraction.keyphrases,
        )

        # Authors -> AUTHORED -> Paper
        for author in raw.get("authors", []):
            author_name = author.strip()
            if not author_name:
                continue
            aid = make_node_id("Author", author_name)
            if not self.graph.has_node(aid):
                self.graph.add_node(
                    aid,
                    id=aid,
                    label=author_name,
                    short_label=author_name,
                    type="Author",
                    color=ENTITY_COLORS["Author"],
                )
            self._add_typed_edge(aid, paper_id, "AUTHORED")

        # Paper -> USES -> Method
        for method in extraction.methods:
            mid = make_node_id("Method", method)
            if not self.graph.has_node(mid):
                self.graph.add_node(
                    mid,
                    id=mid,
                    label=method,
                    short_label=method,
                    type="Method",
                    color=ENTITY_COLORS["Method"],
                )
            self._add_typed_edge(paper_id, mid, "USES")

        # Paper -> ADDRESSES -> Concept
        for concept in extraction.concepts:
            cid = make_node_id("Concept", concept)
            if not self.graph.has_node(cid):
                self.graph.add_node(
                    cid,
                    id=cid,
                    label=concept,
                    short_label=concept,
                    type="Concept",
                    color=ENTITY_COLORS["Concept"],
                )
            self._add_typed_edge(paper_id, cid, "ADDRESSES")

        # Paper -> EVALUATED_ON -> Dataset
        for dataset in extraction.datasets:
            did = make_node_id("Dataset", dataset)
            if not self.graph.has_node(did):
                self.graph.add_node(
                    did,
                    id=did,
                    label=dataset,
                    short_label=dataset,
                    type="Dataset",
                    color=ENTITY_COLORS["Dataset"],
                )
            self._add_typed_edge(paper_id, did, "EVALUATED_ON")

        if rebuild_similarity:
            self.rebuild_embeddings_and_analytics()

        return extraction

    def _add_typed_edge(
        self,
        source: str,
        target: str,
        rel_type: str,
        **attrs: Any,
    ) -> None:
        # Avoid duplicate edges of the same relation type between same pair
        if self.graph.has_edge(source, target):
            for _, data in self.graph[source][target].items():
                if data.get("type") == rel_type:
                    return
        self.graph.add_edge(
            source,
            target,
            key=rel_type,
            type=rel_type,
            color=RELATION_COLORS.get(rel_type, "#94A3B8"),
            **attrs,
        )

    def _link_citations(self) -> None:
        for pid, paper in self.papers.items():
            for ref_id in paper.get("references", []):
                if ref_id in self.papers and ref_id != pid:
                    self._add_typed_edge(pid, ref_id, "CITES")

    def rebuild_embeddings_and_analytics(
        self,
        similarity_threshold: Optional[float] = None,
    ) -> None:
        """Recompute semantic embeddings, SIMILAR_TO edges, PageRank, and communities."""
        if similarity_threshold is not None:
            self.similarity_threshold = float(similarity_threshold)

        # Remove old SIMILAR_TO edges
        to_remove = [
            (u, v, k)
            for u, v, k, d in self.graph.edges(keys=True, data=True)
            if d.get("type") == "SIMILAR_TO"
        ]
        self.graph.remove_edges_from(to_remove)

        paper_list = list(self.papers.values())
        self.embedding_engine.fit(paper_list)
        sim_edges = self.embedding_engine.compute_similarity_edges(
            threshold=self.similarity_threshold,
            max_per_paper=MAX_SIMILARITY_EDGES_PER_PAPER,
        )
        for a, b, score in sim_edges:
            self._add_typed_edge(a, b, "SIMILAR_TO", score=score)

        # Compute PageRank on simple directed projection
        simple_di = nx.DiGraph()
        for n, data in self.graph.nodes(data=True):
            simple_di.add_node(n)
        for u, v, data in self.graph.edges(data=True):
            weight = float(data.get("score", 1.0))
            if data.get("type") == "CITES":
                weight = 2.0
            simple_di.add_edge(u, v, weight=weight)

        if len(simple_di) > 0:
            try:
                self.pagerank_scores = nx.pagerank(simple_di, alpha=PAGE_RANK_ALPHA)
            except Exception:
                self.pagerank_scores = {n: 1.0 / len(simple_di) for n in simple_di.nodes()}

            # Community detection on undirected projection
            undirected = simple_di.to_undirected()
            try:
                comms = list(greedy_modularity_communities(undirected))
                self.communities = {}
                for idx, comm in enumerate(comms):
                    for node_id in comm:
                        self.communities[node_id] = idx
            except Exception:
                self.communities = {n: 0 for n in simple_di.nodes()}

        for n in self.graph.nodes():
            self.graph.nodes[n]["pagerank"] = round(self.pagerank_scores.get(n, 0.0), 5)
            self.graph.nodes[n]["degree"] = self.graph.degree(n)
            self.graph.nodes[n]["community"] = self.communities.get(n, 0)

    # ------------------------------------------------------------------
    # Serialization & Exploration Queries
    # ------------------------------------------------------------------

    @staticmethod
    def _shorten_title(title: str) -> str:
        if ":" in title and len(title.split(":")[0]) <= 28:
            return title.split(":")[0].strip()
        words = title.split()
        if len(words) <= 5:
            return title
        return " ".join(words[:5]) + "…"

    def serialize_graph(
        self,
        entity_types: Optional[List[str]] = None,
        relation_types: Optional[List[str]] = None,
        min_year: Optional[int] = None,
        max_year: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Return filtered nodes + edges ready for interactive canvas rendering."""
        if (
            similarity_threshold is not None
            and abs(similarity_threshold - self.similarity_threshold) > 1e-4
        ):
            self.rebuild_embeddings_and_analytics(similarity_threshold=similarity_threshold)

        allowed_types = set(entity_types) if entity_types else set(ENTITY_COLORS.keys())
        allowed_rels = set(relation_types) if relation_types else set(RELATION_COLORS.keys())

        kept_nodes: Dict[str, Dict[str, Any]] = {}
        for nid, data in self.graph.nodes(data=True):
            ntype = data.get("type", "Concept")
            if ntype not in allowed_types:
                continue
            if ntype == "Paper":
                yr = data.get("year", 2020)
                if min_year is not None and yr < min_year:
                    continue
                if max_year is not None and yr > max_year:
                    continue
            kept_nodes[nid] = {
                "id": nid,
                "label": data.get("label", nid),
                "short_label": data.get("short_label", data.get("label", nid)),
                "type": ntype,
                "color": data.get("color", "#94A3B8"),
                "degree": data.get("degree", 1),
                "pagerank": data.get("pagerank", 0.0),
                "community": data.get("community", 0),
                "year": data.get("year"),
                "venue": data.get("venue"),
                "category": data.get("category"),
                "citations_count": data.get("citations_count"),
            }

        edges_out: List[Dict[str, Any]] = []
        connected_ids = set()
        for u, v, data in self.graph.edges(data=True):
            rtype = data.get("type", "RELATED")
            if rtype not in allowed_rels:
                continue
            if u in kept_nodes and v in kept_nodes:
                edges_out.append({
                    "id": f"{u}__{rtype}__{v}",
                    "source": u,
                    "target": v,
                    "type": rtype,
                    "color": data.get("color", "#64748B"),
                    "score": data.get("score"),
                })
                connected_ids.add(u)
                connected_ids.add(v)

        # Keep papers even if isolated by filters, drop orphan non-paper nodes if year-filtered
        if min_year is not None or max_year is not None:
            kept_nodes = {
                nid: nd
                for nid, nd in kept_nodes.items()
                if nd["type"] == "Paper" or nid in connected_ids
            }

        return {
            "nodes": list(kept_nodes.values()),
            "edges": edges_out,
            "stats": self.get_summary_stats(),
        }

    def get_node_details(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Return rich inspector details and grouped neighbors for a node."""
        if not self.graph.has_node(node_id):
            return None

        data = dict(self.graph.nodes[node_id])
        neighbors_by_rel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        # Outgoing edges
        for _, target, edata in self.graph.out_edges(node_id, data=True):
            rel = edata.get("type", "RELATED")
            tdata = self.graph.nodes[target]
            group_key = rel
            neighbors_by_rel[group_key].append({
                "id": target,
                "label": tdata.get("label", target),
                "type": tdata.get("type", "Unknown"),
                "color": tdata.get("color", "#94A3B8"),
                "year": tdata.get("year"),
                "score": edata.get("score"),
                "direction": "out",
            })

        # Incoming edges
        for source, _, edata in self.graph.in_edges(node_id, data=True):
            rel = edata.get("type", "RELATED")
            sdata = self.graph.nodes[source]
            group_key = f"{rel}_BY" if rel == "CITES" else rel
            neighbors_by_rel[group_key].append({
                "id": source,
                "label": sdata.get("label", source),
                "type": sdata.get("type", "Unknown"),
                "color": sdata.get("color", "#94A3B8"),
                "year": sdata.get("year"),
                "score": edata.get("score"),
                "direction": "in",
            })

        # Sort SIMILAR_TO descending by similarity score
        if "SIMILAR_TO" in neighbors_by_rel:
            neighbors_by_rel["SIMILAR_TO"].sort(
                key=lambda x: x.get("score") or 0.0, reverse=True
            )

        ego_nodes = {node_id}
        for items in neighbors_by_rel.values():
            for it in items:
                ego_nodes.add(it["id"])

        return {
            "node": data,
            "neighbors": dict(neighbors_by_rel),
            "ego_node_ids": list(ego_nodes),
        }

    def find_shortest_path(self, source_id: str, target_id: str) -> Dict[str, Any]:
        """Find the shortest undirected research path between any two graph nodes."""
        if not self.graph.has_node(source_id) or not self.graph.has_node(target_id):
            return {"found": False, "error": "One or both nodes do not exist in the graph."}
        if source_id == target_id:
            nd = self.graph.nodes[source_id]
            return {
                "found": True,
                "hops": 0,
                "node_ids": [source_id],
                "steps": [{"node": dict(nd), "relation": None}],
            }

        undirected = nx.Graph()
        for u, v, d in self.graph.edges(data=True):
            if not undirected.has_edge(u, v):
                undirected.add_edge(u, v, type=d.get("type", "RELATED"))

        try:
            path = nx.shortest_path(undirected, source=source_id, target=target_id)
        except nx.NetworkXNoPath:
            return {"found": False, "error": "No path connects these two entities."}

        steps = []
        edge_ids = []
        for idx, nid in enumerate(path):
            nd = dict(self.graph.nodes[nid])
            rel_info = None
            if idx < len(path) - 1:
                nxt = path[idx + 1]
                # Check forward edge first, then reverse
                if self.graph.has_edge(nid, nxt):
                    ed = next(iter(self.graph[nid][nxt].values()))
                    rel_info = {"type": ed["type"], "direction": "forward"}
                    edge_ids.append(f"{nid}__{ed['type']}__{nxt}")
                elif self.graph.has_edge(nxt, nid):
                    ed = next(iter(self.graph[nxt][nid].values()))
                    rel_info = {"type": ed["type"], "direction": "reverse"}
                    edge_ids.append(f"{nxt}__{ed['type']}__{nid}")
            steps.append({
                "node": {
                    "id": nid,
                    "label": nd.get("label", nid),
                    "type": nd.get("type", "Unknown"),
                    "color": nd.get("color", "#94A3B8"),
                    "year": nd.get("year"),
                },
                "relation_to_next": rel_info,
            })

        return {
            "found": True,
            "hops": len(path) - 1,
            "node_ids": path,
            "edge_ids": edge_ids,
            "steps": steps,
        }

    # ------------------------------------------------------------------
    # Analytics & Schema Export
    # ------------------------------------------------------------------

    def get_summary_stats(self) -> Dict[str, Any]:
        type_counts = Counter(d.get("type", "Unknown") for _, d in self.graph.nodes(data=True))
        rel_counts = Counter(d.get("type", "Unknown") for _, _, d in self.graph.edges(data=True))
        years = [p.get("year", 2020) for p in self.papers.values()]
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "entity_counts": dict(type_counts),
            "relation_counts": dict(rel_counts),
            "min_year": min(years) if years else 2013,
            "max_year": max(years) if years else 2025,
            "similarity_threshold": self.similarity_threshold,
            "communities_count": len(set(self.communities.values())) if self.communities else 0,
            "resolutions_count": len(self.resolution_log),
        }

    def get_analytics(self) -> Dict[str, Any]:
        """Compute research analytics: PageRank leaders, method-concept pairs, dataset usage."""
        # Top papers by PageRank
        paper_nodes = [
            {
                "id": nid,
                "title": d.get("label"),
                "year": d.get("year"),
                "venue": d.get("venue"),
                "category": d.get("category"),
                "citations_count": d.get("citations_count", 0),
                "pagerank": d.get("pagerank", 0.0),
                "degree": d.get("degree", 0),
            }
            for nid, d in self.graph.nodes(data=True)
            if d.get("type") == "Paper"
        ]
        top_papers = sorted(paper_nodes, key=lambda x: x["pagerank"], reverse=True)[:10]

        # Top methods & datasets by connected paper count
        method_counts = Counter()
        concept_counts = Counter()
        dataset_counts = Counter()
        author_counts = Counter()
        method_concept_pairs = Counter()

        for p in self.papers.values():
            for m in p.get("methods", []):
                method_counts[m] += 1
            for c in p.get("concepts", []):
                concept_counts[c] += 1
            for ds in p.get("datasets", []):
                dataset_counts[ds] += 1
            for a in p.get("authors", []):
                author_counts[a] += 1
            for m in p.get("methods", []):
                for c in p.get("concepts", []):
                    method_concept_pairs[(m, c)] += 1

        # Unique entity resolutions
        dedup_res = []
        seen_r = set()
        for r in self.resolution_log:
            key = (r["raw"].lower(), r["canonical"], r["entity_type"])
            if key not in seen_r:
                seen_r.add(key)
                dedup_res.append(r)

        return {
            "stats": self.get_summary_stats(),
            "top_papers": top_papers,
            "top_methods": [{"name": k, "count": v} for k, v in method_counts.most_common(12)],
            "top_concepts": [{"name": k, "count": v} for k, v in concept_counts.most_common(12)],
            "top_datasets": [{"name": k, "count": v} for k, v in dataset_counts.most_common(12)],
            "top_authors": [{"name": k, "count": v} for k, v in author_counts.most_common(10)],
            "method_concept_matrix": [
                {"method": m, "concept": c, "count": cnt}
                for (m, c), cnt in method_concept_pairs.most_common(18)
            ],
            "entity_resolutions": dedup_res[:40],
        }

    def export_cypher_script(self) -> str:
        """Generate an idempotent Neo4j Cypher script to materialize this graph in AuraDB."""
        lines = [
            "// GraphScholar AI — Neo4j AuraDB Export Script",
            "// Run in Neo4j Browser or AuraDB Workspace",
            "",
            "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (p:Paper) REQUIRE p.id IS UNIQUE;",
            "CREATE CONSTRAINT author_id IF NOT EXISTS FOR (a:Author) REQUIRE a.id IS UNIQUE;",
            "CREATE CONSTRAINT method_id IF NOT EXISTS FOR (m:Method) REQUIRE m.id IS UNIQUE;",
            "CREATE CONSTRAINT concept_id IF NOT EXISTS FOR (c:Concept) REQUIRE c.id IS UNIQUE;",
            "CREATE CONSTRAINT dataset_id IF NOT EXISTS FOR (d:Dataset) REQUIRE d.id IS UNIQUE;",
            "",
        ]

        def esc(val: Any) -> str:
            return str(val or "").replace("\\", "\\\\").replace("'", "\\'").replace("\n", " ")

        for nid, d in self.graph.nodes(data=True):
            ntype = d.get("type", "Concept")
            if ntype == "Paper":
                lines.append(
                    f"MERGE (n:Paper {{id: '{esc(nid)}'}}) "
                    f"SET n.title = '{esc(d.get('label'))}', "
                    f"n.year = {int(d.get('year', 2024))}, "
                    f"n.venue = '{esc(d.get('venue'))}', "
                    f"n.category = '{esc(d.get('category'))}', "
                    f"n.citations = {int(d.get('citations_count', 0))};"
                )
            else:
                lines.append(
                    f"MERGE (n:{ntype} {{id: '{esc(nid)}'}}) "
                    f"SET n.name = '{esc(d.get('label'))}';"
                )

        lines.append("")
        for u, v, d in self.graph.edges(data=True):
            rtype = d.get("type", "RELATED")
            if rtype == "SIMILAR_TO" and d.get("score") is not None:
                lines.append(
                    f"MATCH (a {{id: '{esc(u)}'}}), (b {{id: '{esc(v)}'}}) "
                    f"MERGE (a)-[r:SIMILAR_TO]->(b) SET r.score = {float(d['score'])};"
                )
            else:
                lines.append(
                    f"MATCH (a {{id: '{esc(u)}'}}), (b {{id: '{esc(v)}'}}) "
                    f"MERGE (a)-[:{rtype}]->(b);"
                )
        return "\n".join(lines)
