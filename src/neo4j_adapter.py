"""
GraphScholar AI — Optional Neo4j / AuraDB Live Adapter
Connects to a Neo4j AuraDB or local Bolt instance when credentials are provided,
syncs the knowledge graph using parameterized MERGE statements, and runs read-only
Cypher queries directly against Neo4j.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.config import NEO4J_DATABASE, NEO4J_PASSWORD, NEO4J_URI, NEO4J_USERNAME


class Neo4jAdapter:
    """Thin, safe wrapper around the official Neo4j Python driver."""

    def __init__(
        self,
        uri: str = NEO4J_URI,
        username: str = NEO4J_USERNAME,
        password: str = NEO4J_PASSWORD,
        database: str = NEO4J_DATABASE,
    ):
        self.uri = uri
        self.username = username
        self.password = password
        self.database = database
        self.driver = None
        self.connected = False
        self.last_error: Optional[str] = None

    def connect(
        self,
        uri: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Attempt live connection to Neo4j / AuraDB."""
        if uri is not None:
            self.uri = uri.strip()
        if username is not None:
            self.username = username.strip()
        if password is not None:
            self.password = password
        if database is not None:
            self.database = database.strip() or "neo4j"

        if not self.uri or not self.password:
            self.connected = False
            self.last_error = "Neo4j URI and password are required to connect."
            return {"connected": False, "error": self.last_error}

        try:
            from neo4j import GraphDatabase

            if self.driver is not None:
                self.driver.close()
            self.driver = GraphDatabase.driver(
                self.uri, auth=(self.username, self.password)
            )
            self.driver.verify_connectivity()
            self.connected = True
            self.last_error = None
            return {"connected": True, "uri": self.uri, "database": self.database}
        except Exception as exc:
            self.connected = False
            self.driver = None
            self.last_error = str(exc)
            return {"connected": False, "error": self.last_error}

    def disconnect(self) -> None:
        if self.driver is not None:
            try:
                self.driver.close()
            except Exception:
                pass
        self.driver = None
        self.connected = False

    def status(self) -> Dict[str, Any]:
        return {
            "connected": self.connected,
            "uri": self.uri if self.connected else "",
            "database": self.database,
            "mode": "neo4j" if self.connected else "local_networkx",
            "error": self.last_error,
        }

    def sync_graph(self, graph_engine) -> Dict[str, Any]:
        """Push all nodes and edges from KnowledgeGraphEngine to Neo4j via MERGE."""
        if not self.connected or self.driver is None:
            return {"synced": False, "error": "Not connected to Neo4j."}

        try:
            with self.driver.session(database=self.database) as session:
                for nid, d in graph_engine.graph.nodes(data=True):
                    ntype = d.get("type", "Concept")
                    if ntype == "Paper":
                        session.run(
                            "MERGE (n:Paper {id: $id}) "
                            "SET n.title = $title, n.year = $year, n.venue = $venue, "
                            "n.category = $category, n.citations = $citations",
                            id=nid,
                            title=d.get("label", ""),
                            year=int(d.get("year", 2024)),
                            venue=d.get("venue", ""),
                            category=d.get("category", ""),
                            citations=int(d.get("citations_count", 0)),
                        )
                    else:
                        session.run(
                            f"MERGE (n:{ntype} {{id: $id}}) SET n.name = $name",
                            id=nid,
                            name=d.get("label", ""),
                        )

                for u, v, d in graph_engine.graph.edges(data=True):
                    rtype = d.get("type", "RELATED")
                    score = d.get("score")
                    if rtype == "SIMILAR_TO" and score is not None:
                        session.run(
                            "MATCH (a {id: $u}), (b {id: $v}) "
                            "MERGE (a)-[r:SIMILAR_TO]->(b) SET r.score = $score",
                            u=u,
                            v=v,
                            score=float(score),
                        )
                    else:
                        session.run(
                            f"MATCH (a {{id: $u}}), (b {{id: $v}}) MERGE (a)-[:{rtype}]->(b)",
                            u=u,
                            v=v,
                        )
            return {
                "synced": True,
                "nodes": graph_engine.graph.number_of_nodes(),
                "edges": graph_engine.graph.number_of_edges(),
            }
        except Exception as exc:
            return {"synced": False, "error": str(exc)}

    def execute_read_cypher(self, cypher: str) -> List[Dict[str, Any]]:
        """Run a validated read-only Cypher query against live Neo4j."""
        if not self.connected or self.driver is None:
            raise RuntimeError("Neo4j driver is not connected.")
        with self.driver.session(database=self.database) as session:
            result = session.run(cypher)
            return [record.data() for record in result]
