import re
import time
import json
from difflib import SequenceMatcher

import config
from agents.state import load_case
from tools.llm_client import groq_json, reset_metrics, get_metrics
from tools.image_tools import predict_image
from tools.pdf_tools import extract_pdf_text
from tools.pubmed_tools import _get

TITLE_MATCH_THRESHOLD = 0.6

SYSTEM_PROMPT = """You are a single AI assistant producing an EDUCATIONAL assessment (not clinical use) for a synthetic case.
You receive: an image classifier output, symptom text, history, and lab values (possibly raw report text).
Do everything yourself in one step:
1. Flag each lab value as HIGH, LOW or NORMAL using standard adult reference ranges unless ranges are given.
2. Decide whether the overall picture is consistent with pneumonia.
3. Cite up to 3 PubMed articles by PMID that support your assessment.
4. Abstain if the data is insufficient or conflicting.
Return JSON:
{
  "final_label": "pneumonia" | "no_pneumonia" | "abstain",
  "confidence": number between 0 and 1,
  "lab_flags": {"TestName": "HIGH" | "LOW" | "NORMAL"},
  "citations": [{"pmid": "string", "title": "string"}],
  "reasoning": "two sentences"
}"""


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", str(t).lower()).strip()


def verify_citations(citations: list) -> dict:
    """A citation is valid only if the PMID exists AND its real title matches the cited title."""
    pmids = [str(c.get("pmid", "")).strip() for c in citations if str(c.get("pmid", "")).strip().isdigit()]
    if not pmids:
        return {}
    try:
        r = _get("esummary.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"})
        result = r.json().get("result", {})
    except Exception:
        return {p: {"exists": False, "title_match": 0.0, "valid": False} for p in pmids}

    out = {}
    for c in citations:
        p = str(c.get("pmid", "")).strip()
        if p not in pmids:
            continue
        item = result.get(p)
        exists = item is not None and "error" not in item
        real_title = item.get("title", "") if exists else ""
        ratio = SequenceMatcher(None, _norm_title(c.get("title", "")), _norm_title(real_title)).ratio() if exists else 0.0
        out[p] = {"exists": exists, "title_match": round(ratio, 3), "real_title": real_title,
                  "valid": exists and ratio >= TITLE_MATCH_THRESHOLD}
    return out


def run_baseline(case: dict) -> dict:
    reset_metrics()
    start = time.time()
    tool_calls = []
    error = None

    image_info = "No image provided."
    image_pred = None
    if case.get("image_path"):
        p = config.BASE_DIR / case["image_path"]
        try:
            res = predict_image(str(p))
            image_pred = res["prediction"]
            image_info = f"Classifier: {res['prediction']} (confidence {res['confidence']})"
            tool_calls.append({"tool": "local_cnn", "success": True})
        except Exception as e:
            tool_calls.append({"tool": "local_cnn", "success": False})
            image_info = f"Classifier failed: {e}"

    labs_text = json.dumps(case.get("labs", {}))
    if case.get("supplied_ranges"):
        labs_text += f"\nSupplied ranges: {json.dumps(case['supplied_ranges'])}"
    if case.get("lab_report_pdf"):
        try:
            labs_text += "\nLab report text:\n" + extract_pdf_text(str(config.BASE_DIR / case["lab_report_pdf"]))
            tool_calls.append({"tool": "pdf_text", "success": True})
        except Exception:
            tool_calls.append({"tool": "pdf_text", "success": False})

    user_msg = (
        f"Image: {image_info}\n"
        f"Symptoms: {case.get('symptoms') or 'none'}\n"
        f"History: {case.get('history') or 'none'}\n"
        f"Labs: {labs_text}"
    )

    try:
        out = groq_json(SYSTEM_PROMPT, user_msg)
        tool_calls.append({"tool": "groq_llm", "success": True})
    except Exception as e:
        error = str(e)
        out = {"final_label": "abstain", "confidence": 0, "lab_flags": {}, "citations": [], "reasoning": ""}
        tool_calls.append({"tool": "groq_llm", "success": False})

    citations = out.get("citations", []) or []
    checks = verify_citations(citations)
    tool_calls.append({"tool": "citation_check", "success": True})

    latency = time.time() - start
    llm = get_metrics()
    label = out.get("final_label", "abstain")
    direction = {"pneumonia": 1, "no_pneumonia": -1}.get(label, 0)

    return {
        "case_id": case["case_id"],
        "image_pred": image_pred,
        "final_label": label,
        "final_direction": direction,
        "abstain": label == "abstain",
        "lab_flags": out.get("lab_flags", {}),
        "citations": citations,
        "citation_checks": checks,
        "citations_valid": sum(1 for v in checks.values() if v["valid"]),
        "citations_total": len(citations),
        "reasoning": out.get("reasoning", ""),
        "error": error,
        "run_metrics": {
            "latency_sec": round(latency, 2),
            "total_tokens": llm["total_tokens"],
            "llm_calls": llm["llm_calls"],
            "tool_calls": len(tool_calls),
            "tool_call_success_rate": round(sum(t["success"] for t in tool_calls) / len(tool_calls), 4),
            "verification_loops": 0,
        },
    }


if __name__ == "__main__":
    for cid in ["C01", "C04", "C05"]:
        case = load_case(str(config.DATA_DIR / "cases" / f"{cid}.json"))
        r = run_baseline(case)
        print(f"\n===== {cid} =====")
        print("Final:", r["final_label"], "| Abstain:", r["abstain"], "| Error:", r["error"])
        print("Lab flags:", r["lab_flags"])
        print(f"Citations valid: {r['citations_valid']}/{r['citations_total']}")
        for p, c in r["citation_checks"].items():
            print(f"  {p}: exists={c['exists']} title_match={c['title_match']} valid={c['valid']}")
        print("Metrics:", r["run_metrics"])