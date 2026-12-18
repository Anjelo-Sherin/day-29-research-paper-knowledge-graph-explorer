# GraphScholar AI — Research Paper Knowledge Graph Explorer

**Day 29 of 30 Projects in 30 Days** · **Domain:** NLP + Graph Databases · **Level:** Advanced

> *Explore papers, authors, methods, concepts, and benchmark datasets as an interactive knowledge graph — and query it in plain English or safe read-only Cypher.*

---

## Problem Statement

Traditional academic search engines return flat ranked lists of papers, hiding the rich structural relationships across literature: *which methods are used for traffic prediction?*, *which datasets benchmark spatio-temporal graph models?*, *how does a Transformer connect to Graph WaveNet?*, or *which papers are semantically closest even without direct citations?*

**GraphScholar AI** transforms research paper abstracts into a multi-relational **Knowledge Graph** (`Paper`, `Author`, `Method`, `Concept`, `Dataset`) enriched with **entity resolution**, **semantic embedding similarity links (`SIMILAR_TO`)**, **PageRank analytics**, **shortest-path discovery**, **live OpenAlex paper ingestion**, and a **schema-aware Natural Language → Cypher studio** protected by a **Read-Only Safety Guard**.

---

## Architecture & Workflow

```mermaid
flowchart LR
    A["1. Paper Corpus\nSeed arXiv + Live OpenAlex API"] --> B["2. NLP Entity Extraction\nScientific NER + MMR Keyphrases\n+ Entity Resolution"]
    B --> C["3. Knowledge Graph Builder\nNetworkX / Neo4j AuraDB\nAUTHORED, USES, ADDRESSES,\nEVALUATED_ON, CITES"]
    C --> D["4. Semantic Embeddings\nTF-IDF + TruncatedSVD\nCosine SIMILAR_TO Edges"]
    D --> E["5. Safe NL-to-Cypher\nSchema-Aware Prompting\n(Gemini / Local Compiler)\n+ Read-Only Safety Guard"]
    E --> F["6. Redesigned Graph UI\n60 FPS Canvas Explorer,\nInspector, Path Finder,\nAnalytics & Export"]
```

---

## Key Features (Redesigned User-Friendly UI)

- **Full-Bleed 60 FPS Interactive Graph Canvas**: Pan, zoom, drag nodes, hover to spotlight 1-hop neighborhoods, switch between **4 layout modes** (*Force Physics*, *Concentric Rings*, *Entity Clusters*, *Citation Timeline*), toggle **Obsidian Dark / Editorial Light** themes, and export high-resolution PNG snapshots.
- **Natural Language + Cypher Studio**: Ask plain-English questions (e.g., *"Which methods are used for traffic prediction?"*) or edit raw Cypher directly. Matching subgraphs highlight live on the canvas with linked paper cards and tabular Cypher results.
- **Read-Only Cypher Safety Guard**: Statically inspects every generated or user-authored query and blocks write/destructive operations (`CREATE`, `MERGE`, `DELETE`, `DETACH`, `SET`, `REMOVE`, `DROP`, `LOAD CSV`, `CALL dbms.*`).
- **Slide-Over Node Inspector**: Click any node to view metadata (Year, Venue, Citations, PageRank, Cluster), abstract, MMR keyphrases, grouped neighbor chips, cosine similarity bars, 1-hop ego-network focus, and one-click path discovery.
- **Research Bridge & Shortest Path Finder**: Trace the shortest multi-hop research chain connecting any two entities (e.g., `Transformer` → `Traffic Prediction`, `Thomas N. Kipf` → `METR-LA`).
- **Live OpenAlex Search & Custom Abstract Ingestor**: Search real scholarly papers via OpenAlex (zero API key required) or paste any custom abstract, preview extracted entities and synonym normalizations (`GCN → Graph Convolutional Network`), and inject papers into the live graph.
- **Dual Graph Backend**: Works **100% locally out-of-the-box** using NetworkX + built-in Cypher evaluator, with an optional one-click connector + `.cypher` script export for **Neo4j AuraDB Free** and **Google Gemini API**.

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| **Backend API** | FastAPI + Uvicorn + Pydantic | Async REST API, validation, auto OpenAPI docs (`/docs`) |
| **Graph Storage & Analytics** | NetworkX + Neo4j Python Driver | Multi-relational graph, PageRank, modularity clusters, shortest paths, optional AuraDB sync |
| **NLP & Entity Resolution** | Custom Scientific NER + scikit-learn MMR | Extracts Methods, Concepts, Datasets & resolves acronyms/synonyms |
| **Semantic Similarity** | TF-IDF + TruncatedSVD Cosine Embeddings | Builds weighted `SIMILAR_TO` edges and powers semantic fallback search |
| **NL-to-Cypher** | Google Gemini API (optional) + Schema-Aware Local Compiler | Translates natural language into validated read-only Cypher |
| **Frontend UI** | Redesigned Vanilla JS + HTML5 Canvas + Modern CSS | Zero-CDN-dependency 60 FPS interactive explorer with Dark/Light themes |
| **Live Literature Feed** | OpenAlex REST API | No-key live academic paper discovery & abstract reconstruction |

---

## Run in 3 Commands

```bash
git clone https://github.com/Anjelo-Sherin/day-29-research-paper-knowledge-graph-explorer.git
cd day-29-research-paper-knowledge-graph-explorer
pip install -r requirements.txt && python app.py
```

Open **http://127.0.0.1:8529** in your browser (interactive API docs at **http://127.0.0.1:8529/docs**).

### Run with Docker

```bash
docker compose up --build
```

### Run Tests

```bash
pytest tests -v
```

---

## Evaluation & Graph Metrics (Seed Corpus)

| Metric | Value |
|---|---|
| Curated Seed Papers | 36 interconnected papers (2013–2024) across 5 ML domains |
| Total Graph Nodes | ~210 typed nodes (`Paper`, `Author`, `Method`, `Concept`, `Dataset`) |
| Total Typed Edges | ~450+ (`AUTHORED`, `USES`, `ADDRESSES`, `EVALUATED_ON`, `CITES`, `SIMILAR_TO`) |
| Entity Resolutions Logged | 40+ canonical acronym/synonym normalizations audited |
| Read-Only Safety Guard | 100% pass rate blocking destructive Cypher mutations in test suite |
| Automated Test Suite | 12/12 unit & FastAPI integration tests passing |

---

## Limitations & Future Improvements

- **Entity Extraction Scope**: Domain taxonomy excels on ML/AI/Graph literature; papers from unrelated fields rely on unsupervised MMR keyphrase promotion and would benefit from a fine-tuned SciBERT NER model.
- **Local Cypher Evaluator**: Covers standard read-only `MATCH` (0/1/2-hop patterns), `WHERE`, and `LIMIT` clauses locally; complex aggregations (`WITH`, variable-length `[*1..4]`) run natively when connected to a live Neo4j AuraDB instance.
- **Scalability**: Current in-memory canvas renders smoothly up to ~500–800 nodes; WebGL rendering (`Sigma.js` / `Cosmograph`) + Neo4j vector indexes would scale cleanly to 100k+ arXiv papers.

---

## Interview Talking Points

1. **Graph Modelling**: Why separating `Method`, `Concept`, and `Dataset` into first-class typed nodes (rather than string properties on `Paper`) enables multi-hop traversal like *"Which datasets evaluate methods used in traffic prediction?"*
2. **Entity Resolution**: Handling alias fragmentation (`GCN`, `GCNs`, `graph convolution` → `Graph Convolutional Network`) before graph insertion so hub nodes don't fracture into disconnected duplicates.
3. **Safe Text-to-Cypher Generation**: Schema-aware prompting + static AST/keyword read-only guardrails to prevent LLM prompt injection from running `DETACH DELETE` or `CALL dbms.*` against a production graph database.

---

## License

MIT License — see [LICENSE](LICENSE).
