import time
from pathlib import Path

from agents.state import AgentState, trace_entry, tool_entry
from tools.llm_client import groq_json

AGENT = "orchestrator"
MIN_SYMPTOM_WORDS = 4

SYSTEM_PROMPT = """You are the orchestrator of an EDUCATIONAL multi-agent medical assistant (not clinical use).
Given which input modalities are available for a synthetic case, write a short plan.
Return JSON:
{
  "plan_summary": "one or two sentences",
  "focus_points": ["what the agents should pay attention to", "..."]
}"""


def _detect_modalities(state: AgentState) -> dict:
    image_ok = bool(state.get("image_path")) and Path(state["image_path"]).exists()
    symptoms = (state.get("symptoms") or "").strip()
    symptoms_ok = len(symptoms.split()) >= MIN_SYMPTOM_WORDS
    labs_ok = bool(state.get("labs")) or bool(state.get("lab_report_pdf"))
    return {"image": image_ok, "symptoms": symptoms_ok, "labs": labs_ok}


def orchestrator_node(state: AgentState) -> dict:
    start = time.time()
    modalities = _detect_modalities(state)
    available = [m for m, ok in modalities.items() if ok]
    missing = [m for m, ok in modalities.items() if not ok]

    plan = {
        "run_image": modalities["image"],
        "run_clinical": modalities["symptoms"],
        "run_lab": modalities["labs"],
        "missing_modalities": missing,
        "insufficient_data": len(available) < 2,
        "plan_summary": "",
        "focus_points": [],
    }

    tool_calls = []
    errors = []
    try:
        user_msg = (
            f"Case: {state.get('case_id')}\n"
            f"Available modalities: {available}\n"
            f"Missing modalities: {missing}\n"
            f"Symptoms: {state.get('symptoms') or 'none'}\n"
            f"History: {state.get('history') or 'none'}"
        )
        llm_plan = groq_json(SYSTEM_PROMPT, user_msg)
        plan["plan_summary"] = llm_plan.get("plan_summary", "")
        plan["focus_points"] = llm_plan.get("focus_points", [])
        tool_calls.append(tool_entry(AGENT, "groq_llm", True, "plan generated"))
    except Exception as e:
        plan["plan_summary"] = f"Rule-based plan. Available: {available}. Missing: {missing}."
        tool_calls.append(tool_entry(AGENT, "groq_llm", False, str(e)))
        errors.append(f"{AGENT}: LLM plan failed, used rule-based fallback ({e})")

    msg = f"available={available} missing={missing} insufficient={plan['insufficient_data']}"
    return {
        "plan": plan,
        "available_modalities": available,
        "trace": [trace_entry(AGENT, msg, start)],
        "tool_calls": tool_calls,
        "errors": errors,
    }


if __name__ == "__main__":
    import json
    import config
    from agents.state import load_case, make_initial_state

    for cid in ["C01", "C05", "C06"]:
        state = make_initial_state(load_case(str(config.DATA_DIR / "cases" / f"{cid}.json")))
        out = orchestrator_node(state)
        print(f"\n===== {cid} =====")
        print(json.dumps(out["plan"], indent=2, ensure_ascii=False))
        print("Trace:", out["trace"])
        print("Tool calls:", out["tool_calls"])