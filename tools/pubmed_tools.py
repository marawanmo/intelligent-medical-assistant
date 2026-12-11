import json
import time
import hashlib
import xml.etree.ElementTree as ET

import requests

import config

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
REQUEST_DELAY = 0.4  # NCBI limit without API key: 3 requests/sec

PUBMED_STATS = {"calls": 0, "success": 0, "failures": 0, "cache_hits": 0}


def _cache_path(*parts):
    key = hashlib.sha256("||".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return config.CACHE_DIR / f"pubmed_{key}.json"


def _get(endpoint: str, params: dict) -> requests.Response:
    params = dict(params)
    params["email"] = config.NCBI_EMAIL
    params["tool"] = "medical_assistant_edu"
    last_error = None
    for attempt in range(1, config.MAX_RETRIES + 1):
        PUBMED_STATS["calls"] += 1
        try:
            time.sleep(REQUEST_DELAY)
            r = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=20)
            r.raise_for_status()
            PUBMED_STATS["success"] += 1
            return r
        except Exception as e:
            PUBMED_STATS["failures"] += 1
            last_error = e
            print(f"[pubmed] {endpoint} attempt={attempt} failed: {e}")
            time.sleep(config.RETRY_DELAY_SECONDS * attempt)
    raise RuntimeError(f"PubMed {endpoint} failed: {last_error}")


def _fetch_abstracts(pmids: list) -> dict:
    if not pmids:
        return {}
    r = _get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
    root = ET.fromstring(r.content)
    abstracts = {}
    for article in root.findall(".//PubmedArticle"):
        pmid_el = article.find(".//MedlineCitation/PMID")
        if pmid_el is None:
            continue
        parts = []
        for ab in article.findall(".//Abstract/AbstractText"):
            label = ab.attrib.get("Label")
            text = "".join(ab.itertext()).strip()
            if text:
                parts.append(f"{label}: {text}" if label else text)
        abstracts[pmid_el.text] = " ".join(parts)
    return abstracts


def search_pubmed(query: str, max_results: int = 5, with_abstracts: bool = True, use_cache: bool = True) -> dict:
    cache_file = _cache_path(query, max_results, with_abstracts)
    if use_cache and cache_file.exists():
        PUBMED_STATS["cache_hits"] += 1
        return json.loads(cache_file.read_text(encoding="utf-8"))

    try:
        r = _get("esearch.fcgi", {
            "db": "pubmed", "term": query, "retmax": max_results,
            "retmode": "json", "sort": "relevance",
        })
        pmids = r.json()["esearchresult"]["idlist"]

        articles = []
        if pmids:
            r = _get("esummary.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"})
            summary = r.json()["result"]
            abstracts = _fetch_abstracts(pmids) if with_abstracts else {}

            for pmid in pmids:
                item = summary.get(pmid, {})
                articles.append({
                    "pmid": pmid,
                    "title": item.get("title", ""),
                    "journal": item.get("fulljournalname", item.get("source", "")),
                    "year": str(item.get("pubdate", ""))[:4],
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "abstract": abstracts.get(pmid, "")[:1500],
                })

        result = {"query": query, "count": len(articles), "articles": articles, "error": None}
        if use_cache:
            cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result

    except Exception as e:
        return {"query": query, "count": 0, "articles": [], "error": str(e)}


def get_pubmed_stats():
    return dict(PUBMED_STATS)


if __name__ == "__main__":
    q = "pediatric pneumonia chest radiograph procalcitonin CRP"
    res = search_pubmed(q, max_results=3)
    print("Query:", res["query"])
    print("Count:", res["count"], "| Error:", res["error"])
    for a in res["articles"]:
        print(f"\n[{a['pmid']}] {a['title']}")
        print(f"  {a['journal']} ({a['year']})")
        print(f"  {a['url']}")
        print(f"  Abstract: {a['abstract'][:200]}...")

    print("\n=== Second call (cache) ===")
    res2 = search_pubmed(q, max_results=3)
    print("Count:", res2["count"])
    print("Stats:", get_pubmed_stats())