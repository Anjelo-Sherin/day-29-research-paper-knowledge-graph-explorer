# Architecture & System Design — GraphScholar AI

## 1. Property Graph Schema

```cypher
(:Author {id, name})-[:AUTHORED]->(:Paper {id, title, year, venue, category, citations, abstract})
(:Paper)-[:USES]->(:Method {id, name})
(:Paper)-[:ADDRESSES]->(:Concept {id, name})
(:Paper)-[:EVALUATED_ON]->(:Dataset {id, name})
(:Paper)-[:CITES]->(:Paper)
(:Paper)-[:SIMILAR_TO {score}]->(:Paper)
```

## 2. Module Responsibilities

- **`src/nlp_extractor.py`**: Performs boundary-aware scientific taxonomy matching, synonym canonicalization (logging every raw→canonical mapping for auditability), and KeyBERT-style Maximal Marginal Relevance (MMR) keyphrase extraction for out-of-vocabulary abstracts.
- **`src/embeddings.py`**: Fits TF-IDF n-gram + TruncatedSVD L2-normalized latent vectors across the corpus, blending lexical and latent cosine similarity to generate `SIMILAR_TO` edges above a user-configurable threshold.
- **`src/graph_engine.py`**: Owns the `networkx.MultiDiGraph`, dynamically ingests new papers, computes PageRank centrality, greedy modularity communities, shortest research paths, co-occurrence matrices, and Neo4j AuraDB Cypher export scripts.
- **`src/nl_to_cypher.py`**: Translates natural-language research questions into read-only Cypher via optional Google Gemini API or a deterministic schema-aware compiler, enforces the Read-Only Safety Guard, and runs validated queries against live Neo4j or the local Cypher executor.
- **`src/neo4j_adapter.py`**: Manages optional Bolt/AuraDB sessions, parameterized `MERGE` graph syncing, and live read-only Cypher execution.
- **`src/openalex_client.py`**: Queries OpenAlex's public REST API (no key required) and reconstructs full abstracts from inverted indices.
- **`static/graph_canvas.js` & `static/app.js`**: Zero-dependency HTML5 Canvas force-directed physics engine with HiDPI support, 4 layout algorithms, subgraph query highlighting, slide-over inspector, path finder, live ingestor, and analytics views.
