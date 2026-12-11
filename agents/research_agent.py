import time

from agents.state import AgentState, trace_entry, tool_entry
from tools.llm_client import groq_json
from tools.pubmed_tools import search_pubmed

AGENT = "research_agent"
MAX_ARTICLES = 4

POPULATION_FILTER = "(child OR children OR pediatric OR paediatric)"
EXCLUDE_FILTER = "NOT (COVID-19 OR SARS-CoV-2 OR coronavirus)"

QUERY_PROMPT = """You build PubMed search queries for an EDUCATIONAL prototype about pediatric community-acquired pneumonia.
Given the case findings, write ONE concise PubMed query of 3 to 6 plain keywords (no boolean operators, no quotes)
that would retrieve evidence relevant to interpreting these findings together.
Do NOT include age-group words (child, pediatric) and do NOT mention COVID; these filters are added automatically.
Return JSON: {"query": "..."}"""

EVIDENCE_PROMPT = """You are the research agent of an EDUCATIONAL prototype (not clinical use).
You receive case findings and a list of PubMed articles (PMID, title, abstract).
For each article, state whether it supports, contradicts, or only provides background for the case findings.
ONLY use PMIDs from the list. Do not invent articles.
Return JSON:
{
  "evidence": [
    {"pmid": "string", "relevance": "supports" | "contradicts" | "background", "summary": "one sentence"}
  ],
  "overall": "one or two sentences on what the evidence says about the case",
  "evidence_strength": "strong" | "moderate" | "weak" | "insufficient"
}"""


def _apply_filters(query: str) -> str:
    return f"({query}) AND {POPULATION_FILTER} {EXCLUDE_FILTER}"


def _findings_summary(state: AgentState) -> str:
    img = state.get("image_result") or {}
    cli = state.get("clinical_result") or {}
    lab = state.get("lab_result") or {}
    parts = []
    if img and not img.get("skipped"):
        p = img.get("primary") or {}
        parts.append(f"Image: {p.get('prediction')} (confidence {p.get('confidence')})")
        if img.get("second_opinion"):
            s = img["second_opinion"]
            parts.append(f"Image second opinion: {s.get('prediction')} ({s.get('confidence')})")
    if cli and not cli.get("skipped"):
        parts.append(f"Clinical pattern: {cli.get('clinical_pattern')}, symptoms: {cli.get('symptoms')}, "
                     f"pneumonia support: {cli.get('pneumonia_support')}")
    if lab and not lab.get("skipped"):
        abn = ", ".join(f"{r['test']} {r['status']}" for r in lab.get("abnormal", [])) or "none"
        parts.append(f"Abnormal labs: {abn}")
    return "\n".join(parts) or "No findings available."


def _rule_query(state: AgentState) -> str:
    terms = ["pneumonia"]
    lab = state.get("lab_result") or {}
    for r in lab.get("abnormal", []):
        t = r["test"].lower()
        if t in {"crp", "procalcitonin", "wbc"}:
            terms.append(t)
    terms.append("chest radiograph")
    return " ".join(dict.fromkeys(terms))


def _validate_evidence(evidence: list, articles: list) -> tuple:
    valid_ids = {a["pmid"] for a in articles}
    lookup = {a["pmid"]: a for a in articles}
    kept, rejected = [], []
    for e in evidence:
        pmid = str(e.get("pmid", "")).strip()
        if pmid in valid_ids:
            a = lookup[pmid]
            kept.append({
                "pmid": pmid,
                "title": a["title"],
                "year": a["year"],
                "url": a["url"],
                "relevance": e.get("relevance", "background"),
                "summary": e.get("summary", ""),
            })
        else:
            rejected.append(pmid)
    return kept, rejected


def research_agent_node(state: AgentState) -> dict:
    start = time.time()
    tool_calls, errors = [], []
    findings = _findings_summary(state)
    targeted = state.get("targeted_query")

    # 1) Build query
    if targeted:
        query = targeted
        query_source = "verifier_targeted"
    else:
        try:
            query = groq_json(QUERY_PROMPT, findings).get("query", "").strip()
            if not query:
                raise ValueError("empty query")
            query_source = "llm"
            tool_calls.append(tool_entry(AGENT, "groq_llm", True, query))
        except Exception as e:
            query = _rule_query(state)
            query_source = "rule_based"
            tool_calls.append(tool_entry(AGENT, "groq_llm", False, str(e)))

    # 2) Search PubMed (with broader fallback)
    full_query = _apply_filters(query)
    res = search_pubmed(full_query, max_results=MAX_ARTICLES)
    tool_calls.append(tool_entry(AGENT, "pubmed_search", res["error"] is None,
                                 f"{res['count']} results for '{full_query}'"))
    if res["count"] == 0:
        fallback_query = _rule_query(state)
        if fallback_query != query:
            full_query = _apply_filters(fallback_query)
            res = search_pubmed(full_query, max_results=MAX_ARTICLES)
            tool_calls.append(tool_entry(AGENT, "pubmed_search", res["error"] is None,
                                         f"fallback: {res['count']} results for '{full_query}'"))
            query = fallback_query
            query_source += "+fallback"

    articles = res["articles"]
    if not articles:
        errors.append(f"{AGENT}: no PubMed articles found")
        result = {"query": full_query, "query_source": query_source, "evidence": [], "overall": "",
                  "evidence_strength": "insufficient", "rejected_pmids": []}
    else:
        # 3) Assess evidence
        art_text = "\n\n".join(
            f"PMID {a['pmid']} | {a['title']} ({a['year']})\nAbstract: {a['abstract'][:800]}" for a in articles
        )
        try:
            assessed = groq_json(EVIDENCE_PROMPT, f"Case findings:\n{findings}\n\nArticles:\n{art_text}")
            kept, rejected = _validate_evidence(assessed.get("evidence", []), articles)
            tool_calls.append(tool_entry(AGENT, "groq_llm", True, f"{len(kept)} valid, {len(rejected)} rejected"))
            tool_calls.append(tool_entry(AGENT, "citation_validator", True, f"rejected={rejected}"))
            strength = assessed.get("evidence_strength", "weak")
            if not kept:
                strength = "insufficient"
            result = {"query": full_query, "query_source": query_source, "evidence": kept,
                      "overall": assessed.get("overall", ""), "evidence_strength": strength,
                      "rejected_pmids": rejected}
        except Exception as e:
            tool_calls.append(tool_entry(AGENT, "groq_llm", False, str(e)))
            errors.append(f"{AGENT}: evidence assessment failed ({e}), listing articles as background")
            kept = [{"pmid": a["pmid"], "title": a["title"], "year": a["year"], "url": a["url"],
                     "relevance": "background", "summary": ""} for a in articles]
            result = {"query": full_query, "query_source": query_source, "evidence": kept, "overall": "",
                      "evidence_strength": "weak", "rejected_pmids": []}

    # Keep earlier research rounds when the verifier loops
    previous = state.get("research_result") or {}
    rounds = list(previous.get("rounds", []))
    rounds.append(result)
    merged = dict(result)
    merged["rounds"] = rounds

    msg = f"query='{query}' ({query_source}) evidence={len(result['evidence'])} strength={result['evidence_strength']}"
    return {
        "research_result": merged,
        "targeted_query": None,
        "trace": [trace_entry(AGENT, msg, start)],
        "tool_calls": tool_calls,
        "errors": errors,
    }


if __name__ == "__main__":
    import json
    import config
    from agents.state import load_case, make_initial_state
    from agents.orchestrator import orchestrator_node
    from agents.image_agent import image_agent_node
    from agents.clinical_agent import clinical_agent_node
    from agents.lab_agent import lab_agent_node

    def apply(state, update):
        for k, v in update.items():
            if k in {"trace", "tool_calls", "errors"}:
                state[k] = state.get(k, []) + v
            else:
                state[k] = v

    state = make_initial_state(load_case(str(config.DATA_DIR / "cases" / "C01.json")))
    for node in [orchestrator_node, image_agent_node, clinical_agent_node, lab_agent_node, research_agent_node]:
        apply(state, node(state))

    r = dict(state["research_result"])
    r.pop("rounds", None)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    print("\n=== Trace ===")
    for t in state["trace"]:
        print(t)