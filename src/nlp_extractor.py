"""
GraphScholar AI — NLP Entity Extraction, Keyphrase Mining & Entity Resolution
Extracts canonical Methods, Concepts/Tasks, and Datasets from paper titles & abstracts,
combining curated scientific NER patterns with KeyBERT-style MMR keyphrase scoring.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Curated Scientific Taxonomy + Synonym Normalization (Entity Resolution)
# Maps canonical entity name -> list of surface forms / aliases / acronyms
# ---------------------------------------------------------------------------

METHOD_TAXONOMY: Dict[str, List[str]] = {
    "Graph Convolutional Network": [
        "graph convolutional network", "graph convolutional networks",
        "graph convolution", "graph convolutions", "gcn", "gcns",
    ],
    "Spatio-Temporal Graph Convolution": [
        "spatio-temporal graph convolutional network",
        "spatial-temporal graph convolutional network",
        "spatial-temporal graph convolutional networks",
        "spatio-temporal graph convolution", "stgcn", "astgcn",
    ],
    "Diffusion Convolution": [
        "diffusion convolution", "diffusion convolutional", "dcrnn",
    ],
    "Graph Attention Network": [
        "graph attention network", "graph attention networks",
        "graph multi-attention network", "gat", "gman",
    ],
    "Graph Neural Network": [
        "graph neural network", "graph neural networks", "gnn", "gnns",
        "graph message passing", "message passing",
    ],
    "Relational Graph Convolutional Network": [
        "relational graph convolutional network",
        "relational graph convolutional networks",
        "multi-relational graph convolutional network",
        "rgcn", "r-gcn", "compgcn",
    ],
    "Transformer": [
        "transformer", "transformers", "vision transformer", "pdformer",
    ],
    "Self-Attention": [
        "self-attention", "multi-head self-attention", "multi-head attention",
        "spatial attention", "temporal attention", "spatial-temporal self-attention",
        "cross-attention", "flashattention", "exact attention",
    ],
    "BERT": [
        "bert", "sentence-bert", "sbert", "scibert", "kg-bert", "colbert",
        "bidirectional transformers", "masked language modeling",
    ],
    "Large Language Model": [
        "large language model", "large language models", "llm", "llms",
        "foundation language models", "gpt-3", "llama", "mixtral",
    ],
    "Retrieval-Augmented Generation": [
        "retrieval-augmented generation", "graphrag", "graph rag", "rag",
    ],
    "Dense Passage Retrieval": [
        "dense passage retrieval", "dense neural retriever", "dual-encoder",
        "late-interaction", "late interaction", "dense retrieval",
    ],
    "Low-Rank Adaptation": [
        "low-rank adaptation", "lora", "low-rank decomposition",
    ],
    "Mixture of Experts": [
        "mixture of experts", "sparse mixture of experts", "moe",
    ],
    "Diffusion Model": [
        "diffusion model", "diffusion models",
        "denoising diffusion probabilistic models",
        "latent diffusion models", "latent diffusion", "ddpm",
    ],
    "Contrastive Learning": [
        "contrastive learning", "in-batch negative", "siamese", "triplet network",
    ],
    "Knowledge Graph Embedding": [
        "knowledge graph embedding", "transe", "rotate",
        "translating embeddings", "relational rotation",
    ],
    "Recurrent Neural Network": [
        "recurrent neural network", "sequence-to-sequence", "lstm", "rnn",
    ],
    "Dilated Causal Convolution": [
        "dilated causal convolution", "graph wavenet", "gated temporal convolutions",
    ],
    "Neural ODE": [
        "neural ordinary differential equations", "neural ode", "graph ode", "stgode",
    ],
    "Residual Learning": [
        "residual learning", "residual mappings", "resnet", "skip connections",
    ],
    "Random Walk Sampling": [
        "random walk", "random-walk", "node2vec", "neighborhood sampling", "graphsage",
    ],
    "Sentence Embeddings": [
        "sentence embeddings", "dense embedding", "document embedding",
        "cosine similarity", "faiss",
    ],
    "Maximal Marginal Relevance": [
        "maximal marginal relevance", "mmr", "embedrank", "keybert",
    ],
}

CONCEPT_TAXONOMY: Dict[str, List[str]] = {
    "Traffic Prediction": [
        "traffic prediction", "traffic forecasting", "traffic flow forecasting",
        "traffic flow prediction", "traffic speed prediction",
        "spatio-temporal forecasting", "urban traffic",
    ],
    "Node Classification": [
        "node classification", "semi-supervised node classification",
        "entity classification",
    ],
    "Link Prediction": [
        "link prediction", "triple classification",
    ],
    "Knowledge Graph Completion": [
        "knowledge graph completion", "knowledge graphs", "knowledge graph",
        "entity-relation", "multi-relational",
    ],
    "Question Answering": [
        "question answering", "open-domain question answering", "qa",
    ],
    "Semantic Search": [
        "semantic search", "semantic textual similarity", "passage search",
        "passage ranking", "information retrieval", "recommendation",
    ],
    "Keyphrase Extraction": [
        "keyphrase extraction", "named entity recognition", "relation extraction",
    ],
    "Language Modeling": [
        "language understanding", "in-context learning", "few-shot",
        "zero-shot", "machine translation", "text generation",
        "query-focused summarization", "natural language processing",
    ],
    "Image Recognition": [
        "image recognition", "image classification", "object detection",
        "zero-shot image classification",
    ],
    "Image Generation": [
        "image generation", "image synthesis", "text-to-image generation",
    ],
    "Graph Representation Learning": [
        "graph representation learning", "inductive representation learning",
        "node representations", "node embeddings", "community detection",
        "over-smoothing",
    ],
    "Long-Context Efficiency": [
        "long-context", "memory-efficient", "io-awareness", "fine-tuning",
        "parameter-efficient", "inference latency",
    ],
}

DATASET_TAXONOMY: Dict[str, List[str]] = {
    "METR-LA": ["metr-la", "metr la"],
    "PEMS-BAY": ["pems-bay", "pems bay"],
    "PeMS04": ["pems04", "pems-04"],
    "PeMS08": ["pems08", "pems-08"],
    "PeMSD7": ["pemsd7"],
    "NYCTaxi": ["nyctaxi", "nyc taxi"],
    "Cora": ["cora"],
    "CiteSeer": ["citeseer"],
    "PubMed": ["pubmed"],
    "FB15k-237": ["fb15k-237", "freebase"],
    "WN18RR": ["wn18rr", "wordnet"],
    "SQuAD": ["squad"],
    "GLUE": ["glue", "superglue"],
    "WMT-2014": ["wmt-2014", "wmt14"],
    "TriviaQA": ["triviaqa"],
    "Natural Questions": ["natural questions"],
    "MS MARCO": ["ms marco", "msmarco"],
    "MMLU": ["mmlu"],
    "ImageNet": ["imagenet"],
    "COCO": ["coco"],
    "CIFAR": ["cifar", "cifar-10", "cifar-100"],
    "LAION": ["laion"],
    "Wikipedia": ["wikipedia"],
    "Reddit": ["reddit"],
}

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "into", "over", "using", "based", "via", "across", "their", "our", "can",
    "which", "such", "more", "than", "without", "both", "each", "between",
    "paper", "propose", "introduce", "present", "show", "results", "experiments",
    "evaluated", "benchmark", "benchmarks", "model", "models", "method", "methods",
    "approach", "framework", "architecture", "system", "systems", "data",
    "dataset", "datasets", "performance", "accuracy", "strong", "large",
    "scale", "high", "new", "novel", "recent", "existing", "standard",
}


@dataclass
class ExtractionResult:
    """Structured output of NLP extraction for a single paper."""
    methods: List[str] = field(default_factory=list)
    concepts: List[str] = field(default_factory=list)
    datasets: List[str] = field(default_factory=list)
    keyphrases: List[str] = field(default_factory=list)
    resolutions: List[Dict[str, str]] = field(default_factory=list)


def _match_taxonomy(
    text: str,
    taxonomy: Dict[str, List[str]],
    entity_type: str,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """Match aliases with word-boundary regex and record entity resolutions."""
    text_lower = text.lower()
    matched: List[str] = []
    resolutions: List[Dict[str, str]] = []

    for canonical, aliases in taxonomy.items():
        # Sort longest aliases first so multi-word phrases match before acronyms
        for alias in sorted(aliases, key=len, reverse=True):
            pattern = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
            m = re.search(pattern, text_lower)
            if m:
                matched.append(canonical)
                raw_surface = text[m.start():m.end()]
                if raw_surface.lower() != canonical.lower():
                    resolutions.append({
                        "raw": raw_surface,
                        "canonical": canonical,
                        "entity_type": entity_type,
                    })
                break

    return matched, resolutions


def extract_mmr_keyphrases(
    text: str,
    top_n: int = 5,
    diversity: float = 0.55,
) -> List[str]:
    """
    KeyBERT-inspired unsupervised keyphrase extraction using TF-IDF n-gram
    embeddings + Maximal Marginal Relevance (MMR) for topical diversity.
    """
    clean = re.sub(r"[^a-zA-Z0-9\-\s]", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    if len(clean.split()) < 6:
        return []

    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            stop_words="english",
            min_df=1,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b",
        )
        doc_vec = vectorizer.fit_transform([clean])
        candidates = vectorizer.get_feature_names_out()
        if len(candidates) == 0:
            return []

        # Filter out trivial stopword phrases and keep informative 2-3 word technical terms first
        valid_candidates = []
        for cand in candidates:
            tokens = cand.lower().split()
            if all(t in STOPWORDS for t in tokens):
                continue
            if len(tokens) == 1 and len(tokens[0]) < 5:
                continue
            valid_candidates.append(cand)

        if not valid_candidates:
            return []

        cand_vecs = vectorizer.transform(valid_candidates)
        doc_sims = cosine_similarity(cand_vecs, doc_vec).ravel()

        # Slightly boost multi-word scientific phrases over single tokens
        boosts = np.array([1.22 if " " in c else 1.0 for c in valid_candidates])
        doc_sims = doc_sims * boosts

        cand_sim_matrix = cosine_similarity(cand_vecs)
        selected_indices: List[int] = []
        candidate_indices = list(range(len(valid_candidates)))

        # Pick first best candidate
        best_idx = int(np.argmax(doc_sims))
        selected_indices.append(best_idx)
        candidate_indices.remove(best_idx)

        while len(selected_indices) < min(top_n, len(valid_candidates)) and candidate_indices:
            mmr_scores = []
            for idx in candidate_indices:
                relevance = doc_sims[idx]
                redundancy = max(cand_sim_matrix[idx, s] for s in selected_indices)
                score = (1.0 - diversity) * relevance - diversity * redundancy
                mmr_scores.append((score, idx))
            mmr_scores.sort(reverse=True)
            next_idx = mmr_scores[0][1]
            selected_indices.append(next_idx)
            candidate_indices.remove(next_idx)

        return [valid_candidates[i].title() for i in selected_indices]
    except Exception:
        return []


def extract_entities(title: str, abstract: str, category: str = "") -> ExtractionResult:
    """Run full entity extraction + resolution + MMR keyphrase extraction on a paper."""
    combined = f"{title}. {abstract} {category}".strip()

    methods, m_res = _match_taxonomy(combined, METHOD_TAXONOMY, "Method")
    concepts, c_res = _match_taxonomy(combined, CONCEPT_TAXONOMY, "Concept")
    datasets, d_res = _match_taxonomy(combined, DATASET_TAXONOMY, "Dataset")
    keyphrases = extract_mmr_keyphrases(f"{title}. {abstract}", top_n=5)

    # If a newly ingested paper falls outside our core taxonomy, promote top MMR keyphrases to Concepts
    if not concepts and keyphrases:
        concepts = keyphrases[:2]
    if not methods and len(keyphrases) >= 3:
        methods = [keyphrases[2]]

    # Deduplicate resolutions
    seen_res = set()
    unique_resolutions: List[Dict[str, str]] = []
    for r in m_res + c_res + d_res:
        key = (r["raw"].lower(), r["canonical"], r["entity_type"])
        if key not in seen_res:
            seen_res.add(key)
            unique_resolutions.append(r)

    return ExtractionResult(
        methods=sorted(set(methods)),
        concepts=sorted(set(concepts)),
        datasets=sorted(set(datasets)),
        keyphrases=keyphrases,
        resolutions=unique_resolutions,
    )


def normalize_entity_mention(text: str) -> Tuple[str, str]:
    """
    Resolve a user query mention (e.g., 'GCN', 'traffic forecasting', 'METR-LA')
    to its canonical entity name and entity type if known.
    """
    q = text.strip().lower()
    for etype, tax in [
        ("Method", METHOD_TAXONOMY),
        ("Concept", CONCEPT_TAXONOMY),
        ("Dataset", DATASET_TAXONOMY),
    ]:
        for canonical, aliases in tax.items():
            if q == canonical.lower() or q in aliases:
                return canonical, etype
    return text.strip(), "Unknown"
