"""
GraphScholar AI — Live OpenAlex API Client (Zero API Key Required)
Searches real scholarly works on OpenAlex, reconstructs abstracts from
OpenAlex's inverted abstract index, and returns clean paper records ready
for instant NLP extraction & knowledge graph ingestion.
"""

from __future__ import annotations

from typing import Any, Dict, List

import httpx

OPENALEX_WORKS_URL = "https://api.openalex.org/works"


def reconstruct_abstract(inverted_index: Dict[str, List[int]] | None) -> str:
    """Reconstruct plain text abstract from OpenAlex's abstract_inverted_index."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    positioned: List[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for pos in positions:
            positioned.append((pos, word))
    positioned.sort(key=lambda item: item[0])
    return " ".join(w for _, w in positioned)


async def search_openalex_papers(query: str, per_page: int = 8) -> Dict[str, Any]:
    """Query the public OpenAlex API for real academic papers matching `query`."""
    q = query.strip()
    if not q:
        return {"ok": False, "error": "Search query cannot be empty.", "results": []}

    params = {
        "search": q,
        "per-page": min(max(per_page, 1), 15),
        "sort": "cited_by_count:desc",
        "filter": "has_abstract:true",
    }
    headers = {"User-Agent": "GraphScholarAI/1.0 (https://github.com/Anjelo-Sherin)"}

    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(OPENALEX_WORKS_URL, params=params, headers=headers)
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:
        return {
            "ok": False,
            "error": f"OpenAlex search unavailable right now ({exc}). You can still ingest custom abstracts offline!",
            "results": [],
        }

    papers: List[Dict[str, Any]] = []
    for work in payload.get("results", []):
        title = work.get("title") or work.get("display_name") or ""
        abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
        if not title or not abstract:
            continue

        authors = [
            a.get("author", {}).get("display_name", "")
            for a in work.get("authorships", [])[:6]
            if a.get("author", {}).get("display_name")
        ]
        venue = (
            (work.get("primary_location") or {})
            .get("source", {}) or {}
        ).get("display_name") or "OpenAlex"
        year = work.get("publication_year") or 2024
        doi_url = work.get("doi") or work.get("id") or ""
        concepts_raw = [
            c.get("display_name", "")
            for c in work.get("concepts", [])[:3]
            if c.get("display_name")
        ]

        papers.append({
            "openalex_id": work.get("id", ""),
            "title": title,
            "authors": authors or ["Unknown Author"],
            "year": int(year),
            "venue": venue[:40],
            "category": concepts_raw[0] if concepts_raw else "OpenAlex Import",
            "citations_count": int(work.get("cited_by_count") or 0),
            "url": doi_url,
            "abstract": abstract[:1500],
        })

    return {"ok": True, "query": q, "count": len(papers), "results": papers}
