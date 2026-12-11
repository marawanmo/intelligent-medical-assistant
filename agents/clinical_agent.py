import re
import time

from agents.state import AgentState, trace_entry, tool_entry
from tools.llm_client import groq_json

AGENT = "clinical_agent"

# Small local knowledge base (educational) used for retrieval
KNOWLEDGE_BASE = [
    {"id": "KB1", "keywords": ["fever", "cough", "tachypnea", "fast breathing", "crackles"],
     "text": "Fever with cough and fast breathing or crackles is a classic clinical pattern of lower respiratory tract infection such as pneumonia in children."},
    {"id": "KB2", "keywords": ["chest indrawing", "retractions", "lethargic", "lethargy", "difficulty breathing"],
     "text": "Chest indrawing, lethargy or marked breathing difficulty are danger signs suggesting more severe lower respiratory illness."},
    {"id": "KB3", "keywords": ["runny nose", "sneezing", "sore throat", "nasal congestion", "mild"],
     "text": "Runny nose, sneezing, sore throat and nasal congestion without fever or breathing difficulty usually indicate upper respiratory infection rather than pneumonia."},
    {"id": "KB4", "keywords": ["pleuritic", "chest pain", "productive cough", "high fever"],
     "text": "High fever with productive cough and pleuritic chest pain is suggestive of bacterial pneumonia."},
    {"id": "KB5", "keywords": ["asthma", "wheeze", "wheezing", "inhaler"],
     "text": "Asthma can cause cough and breathing difficulty and may coexist with or mimic pneumonia; radiographic and laboratory context helps distinguish them."},
    {"id": "KB6", "keywords": ["preterm", "premature"],
     "text": "A history of preterm birth is a risk factor for more severe respiratory infections in early childhood."},
    {"id": "KB7", "keywords": ["dry cough", "playing normally", "no fever"],
     "text": "A short mild dry cough in an active afebrile child is a low-risk presentation and is not typical of pneumonia."},
]

SYSTEM_PROMPT = """You are the clinical analysis agent of an EDUCATIONAL prototype (not clinical use, no diagnosis, no treatment advice).
Extract structured information from a synthetic case's symptom text and history, using the retrieved knowledge snippets.
Return JSON:
{
  "age": "string or null",
  "symptoms": ["list of symptoms"],
  "duration": "string or null",
  "temperature_c": number or null,
  "respiratory_signs": ["list"],
  "danger_signs": ["list"],
  "relevant_history": ["list"],
  "clinical_pattern": "lower_respiratory" | "upper_respiratory" | "non_specific",
  "pneumonia_support": "supports" | "against" | "neutral",
  "confidence": number between 0 and 1,
  "reasoning": "one or two sentences",
  "used_knowledge_ids": ["KB ids you relied on"]
}"""


def retrieve_knowledge(text: str, top_k: int = 3) -> list:
    t = text.lower()
    scored = []
    for item in KNOWLEDGE_BASE:
        score = sum(1 for kw in item["keywords"] if kw in t)
        if score > 0:
            scored.append((score, item))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def _rule_based(symptoms: str, history: str) -> dict:
    t = f"{symptoms} {history}".lower()
    temp_match = re.search(r"(\d{2}(?:\.\d)?)\s*c\b", t)
    temp = float(temp_match.group(1)) if temp_match else None
    lower = any(k in t for k in ["fast breathing", "crackles", "chest indrawing", "pleuritic", "productive cough"])
    upper = any(k in t for k in ["runny nose", "sneezing", "sore throat", "nasal congestion"])
    fever = temp is not None and temp >= 38.0

    if lower or (fever and "cough" in t):
        pattern, support = "lower_respiratory", "supports"
    elif upper or "no fever" in t:
        pattern, support = "upper_respiratory", "against"
    else:
        pattern, support = "non_specific", "neutral"

    return {
        "age": None, "symptoms": [], "duration": None, "temperature_c": temp,
        "respiratory_signs": [], "danger_signs": [], "relevant_history": [],
        "clinical_pattern": pattern, "pneumonia_support": support, "confidence": 0.5,
        "reasoning": "Rule-based keyword fallback.", "used_knowledge_ids": [],
    }


def clinical_agent_node(state: AgentState) -> dict:
    start = time.time()

    if not state.get("plan", {}).get("run_clinical"):
        return {
            "clinical_result": {"skipped": True, "reason": "symptoms missing or too short"},
            "trace": [trace_entry(AGENT, "skipped (insufficient symptoms)", start)],
        }

    symptoms = state.get("symptoms", "")
    history = state.get("history", "")
    tool_calls, errors = [], []

    knowledge = retrieve_knowledge(f"{symptoms} {history}")
    tool_calls.append(tool_entry(AGENT, "knowledge_retrieval", True, ",".join(k["id"] for k in knowledge)))

    kb_text = "\n".join(f"[{k['id']}] {k['text']}" for k in knowledge) or "No snippets retrieved."
    user_msg = f"Symptoms: {symptoms}\nHistory: {history or 'none'}\n\nRetrieved knowledge:\n{kb_text}"

    try:
        result = groq_json(SYSTEM_PROMPT, user_msg)
        result["method"] = "llm"
        tool_calls.append(tool_entry(AGENT, "groq_llm", True, result.get("pneumonia_support", "")))
    except Exception as e:
        result = _rule_based(symptoms, history)
        result["method"] = "rule_based_fallback"
        tool_calls.append(tool_entry(AGENT, "groq_llm", False, str(e)))
        errors.append(f"{AGENT}: LLM failed, used rule-based fallback ({e})")

    if result.get("pneumonia_support") not in {"supports", "against", "neutral"}:
        result["pneumonia_support"] = "neutral"
    result["retrieved_knowledge"] = knowledge

    msg = f"pattern={result.get('clinical_pattern')} support={result.get('pneumonia_support')} method={result['method']}"
    return {
        "clinical_result": result,
        "trace": [trace_entry(AGENT, msg, start)],
        "tool_calls": tool_calls,
        "errors": errors,
    }


if __name__ == "__main__":
    import json
    import config
    from agents.state import load_case, make_initial_state

    for cid in ["C01", "C04", "C08"]:
        state = make_initial_state(load_case(str(config.DATA_DIR / "cases" / f"{cid}.json")))
        state["plan"] = {"run_clinical": True}
        out = clinical_agent_node(state)
        r = dict(out["clinical_result"])
        r.pop("retrieved_knowledge", None)
        print(f"\n===== {cid} =====")
        print(json.dumps(r, indent=2, ensure_ascii=False))
        print("Tool calls:", out["tool_calls"])