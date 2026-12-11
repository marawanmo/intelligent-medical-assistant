import time

import config
from agents.state import AgentState, trace_entry, tool_entry
from tools.llm_client import groq_chat

AGENT = "verifier_agent"

LABELS = {1: "pattern consistent with pneumonia", -1: "no pneumonia pattern identified", 0: "indeterminate"}

RATIONALE_PROMPT = """You are the verification agent of an EDUCATIONAL prototype (not clinical use, no diagnosis, no treatment).
Write 2 to 3 plain sentences explaining the verification decision below: how the image, clinical and lab findings
relate, what conflicts existed, and why the final status was chosen. Do not add new medical claims."""


def _image_direction(label: str) -> int:
    return {"pneumonia": 1, "normal": -1}.get((label or "").lower(), 0)


def _support_direction(support: str) -> int:
    return {"supports": 1, "against": -1}.get((support or "").lower(), 0)


def _targeted_query(img_dir: int) -> str:
    if img_dir == 1:
        return "radiographic pneumonia mild symptoms normal inflammatory markers"
    if img_dir == -1:
        return "clinical pneumonia normal chest radiograph sensitivity"
    return "chest radiograph interpretation agreement pneumonia"


def _validation_checks(state: AgentState) -> list:
    notes = []
    research = state.get("research_result") or {}
    if research.get("rejected_pmids"):
        notes.append(f"Removed citations not found in retrieved results: {research['rejected_pmids']}")
    if research.get("evidence_strength") in {"weak", "insufficient"}:
        notes.append(f"Literature evidence strength is {research.get('evidence_strength')}.")
    lab = state.get("lab_result") or {}
    if lab.get("n_unknown"):
        notes.append(f"{lab['n_unknown']} lab test(s) had no reference range and were not interpreted.")
    for e in state.get("errors", []):
        notes.append(f"Tool issue: {e}")
    return notes


def _decide(state: AgentState) -> dict:
    plan = state.get("plan") or {}
    img = state.get("image_result") or {}
    cli = state.get("clinical_result") or {}
    lab = state.get("lab_result") or {}
    research = state.get("research_result") or {}
    loops = state.get("verification_loops", 0)

    uncertainty = _validation_checks(state)
    conflicts = []

    if plan.get("insufficient_data"):
        return {"status": "insufficient", "decision": "abstain", "final_direction": 0,
                "confidence_level": "none", "conflicts": [],
                "uncertainty_notes": uncertainty + [f"Missing modalities: {plan.get('missing_modalities')}"]}

    primary = (img.get("primary") or {}) if not img.get("skipped") else {}
    img_dir = _image_direction(primary.get("prediction"))
    if primary.get("uncertain"):
        uncertainty.append("Image classifier confidence is below threshold.")
        img_dir = 0
    cli_dir = 0 if cli.get("skipped") else _support_direction(cli.get("pneumonia_support"))
    lab_dir = 0 if lab.get("skipped") else _support_direction(lab.get("infection_marker_support"))

    others = [d for d in (cli_dir, lab_dir) if d != 0]
    others_consensus = others[0] if others and all(d == others[0] for d in others) else 0

    if img_dir != 0 and others_consensus != 0 and img_dir != others_consensus:
        conflicts.append(f"Image ({primary.get('prediction')}) disagrees with clinical/lab findings.")
    if cli_dir != 0 and lab_dir != 0 and cli_dir != lab_dir:
        conflicts.append("Clinical findings disagree with laboratory markers.")

    second_done = img.get("second_opinion_done", False)
    image_available = bool(plan.get("run_image"))

    # ----- Conflict handling -----
    if conflicts:
        if not second_done and image_available and loops < config.MAX_VERIFICATION_LOOPS:
            return {"status": "conflict", "decision": "request_second_analysis", "final_direction": 0,
                    "confidence_level": "none", "conflicts": conflicts, "uncertainty_notes": uncertainty,
                    "targeted_query": _targeted_query(img_dir)}

        if second_done:
            second = img.get("second_opinion") or {}
            s_dir = _image_direction(second.get("prediction"))
            strength = research.get("evidence_strength", "insufficient")
            uncertainty.append(f"Second image analysis result: {second.get('prediction')}.")

            image_conflict = any(c.startswith("Image") for c in conflicts)
            if image_conflict and others_consensus != 0:
                if s_dir == others_consensus:
                    return {"status": "conflict_resolved", "decision": "finalize",
                            "final_direction": others_consensus, "confidence_level": "moderate",
                            "conflicts": conflicts, "uncertainty_notes": uncertainty
                            + ["Primary image classifier was overruled by the second analysis and clinical/lab agreement."]}
                if s_dir == 0 and strength != "insufficient":
                    return {"status": "conflict_resolved", "decision": "finalize",
                            "final_direction": others_consensus, "confidence_level": "low",
                            "conflicts": conflicts, "uncertainty_notes": uncertainty
                            + ["Image remained indeterminate; conclusion relies on clinical and lab agreement."]}
            elif s_dir != 0 and s_dir == img_dir:
                return {"status": "conflict_resolved", "decision": "finalize",
                        "final_direction": s_dir, "confidence_level": "low",
                        "conflicts": conflicts, "uncertainty_notes": uncertainty}

        return {"status": "conflict_unresolved", "decision": "abstain", "final_direction": 0,
                "confidence_level": "none", "conflicts": conflicts,
                "uncertainty_notes": uncertainty + ["Conflict persisted after re-analysis and targeted literature search."]}

    # ----- No conflict -----
    votes = [d for d in (img_dir, cli_dir, lab_dir) if d != 0]
    if len(votes) < 2:
        return {"status": "insufficient", "decision": "abstain", "final_direction": 0,
                "confidence_level": "none", "conflicts": [],
                "uncertainty_notes": uncertainty + ["Fewer than two modalities gave a directional finding."]}

    final_dir = 1 if sum(votes) > 0 else -1
    level = "high" if len(votes) == 3 else "moderate"
    if research.get("evidence_strength") in {"weak", "insufficient"}:
        level = "moderate" if level == "high" else "low"
    return {"status": "consistent", "decision": "finalize", "final_direction": final_dir,
            "confidence_level": level, "conflicts": [], "uncertainty_notes": uncertainty}


def verifier_agent_node(state: AgentState) -> dict:
    start = time.time()
    tool_calls = []
    verdict = _decide(state)
    verdict["final_label"] = "abstain" if verdict["decision"] == "abstain" else LABELS[verdict["final_direction"]]
    tool_calls.append(tool_entry(AGENT, "validation_functions", True,
                                 f"{verdict['status']} -> {verdict['decision']}"))

    # LLM rationale (skip while looping to save tokens)
    if verdict["decision"] != "request_second_analysis":
        summary = (
            f"Status: {verdict['status']}\nDecision: {verdict['decision']}\nFinal label: {verdict['final_label']}\n"
            f"Confidence: {verdict['confidence_level']}\nConflicts: {verdict['conflicts']}\n"
            f"Uncertainty notes: {verdict['uncertainty_notes']}"
        )
        try:
            verdict["rationale"] = groq_chat(RATIONALE_PROMPT, summary).strip()
            tool_calls.append(tool_entry(AGENT, "groq_llm", True, "rationale"))
        except Exception as e:
            verdict["rationale"] = f"Status {verdict['status']}; decision {verdict['decision']}."
            tool_calls.append(tool_entry(AGENT, "groq_llm", False, str(e)))
    else:
        verdict["rationale"] = "Conflict detected; requesting second image analysis and targeted literature search."

    update = {
        "verification": verdict,
        "abstain": verdict["decision"] == "abstain",
        "trace": [trace_entry(AGENT, f"{verdict['status']} -> {verdict['decision']} ({verdict['final_label']})", start)],
        "tool_calls": tool_calls,
    }

    if verdict["decision"] == "request_second_analysis":
        update["verification_loops"] = state.get("verification_loops", 0) + 1
        update["second_image_requested"] = True
        update["targeted_query"] = verdict.get("targeted_query")

    return update


if __name__ == "__main__":
    import config as cfg
    from agents.state import load_case, make_initial_state
    from agents.orchestrator import orchestrator_node
    from agents.image_agent import image_agent_node
    from agents.clinical_agent import clinical_agent_node
    from agents.lab_agent import lab_agent_node
    from agents.research_agent import research_agent_node

    def apply(state, update):
        for k, v in update.items():
            if k in {"trace", "tool_calls", "errors"}:
                state[k] = state.get(k, []) + v
            else:
                state[k] = v

    for cid in ["C01", "C04", "C05"]:
        state = make_initial_state(load_case(str(cfg.DATA_DIR / "cases" / f"{cid}.json")))
        for node in [orchestrator_node, image_agent_node, clinical_agent_node, lab_agent_node,
                     research_agent_node, verifier_agent_node]:
            apply(state, node(state))

        while state["verification"]["decision"] == "request_second_analysis":
            for node in [image_agent_node, research_agent_node, verifier_agent_node]:
                apply(state, node(state))

        v = state["verification"]
        print(f"\n===== {cid} =====")
        print("Status:", v["status"], "| Decision:", v["decision"])
        print("Final:", v["final_label"], "| Confidence:", v["confidence_level"])
        print("Loops:", state["verification_loops"])
        print("Conflicts:", v["conflicts"])
        print("Uncertainty:", v["uncertainty_notes"])
        print("Rationale:", v["rationale"])
        print("Trace:")
        for t in state["trace"]:
            print("  ", t["agent"], "->", t["message"])