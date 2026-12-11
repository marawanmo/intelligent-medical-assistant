import time

from agents.state import AgentState, trace_entry, tool_entry
from tools.image_tools import predict_image, gradcam_heatmap
from tools.gemini_image import gemini_image_findings

AGENT = "image_agent"


def _first_pass(state: AgentState):
    tool_calls, errors = [], []
    image_path = state["image_path"]
    result = {"primary": None, "second_opinion": None, "heatmap_path": None, "second_opinion_done": False}

    # Primary: local CNN
    try:
        result["primary"] = predict_image(image_path)
        tool_calls.append(tool_entry(AGENT, "local_cnn", True, result["primary"]["prediction"]))
    except Exception as e:
        tool_calls.append(tool_entry(AGENT, "local_cnn", False, str(e)))
        errors.append(f"{AGENT}: local CNN failed ({e}), falling back to Gemini")

    # Fallback: Gemini if CNN failed
    if result["primary"] is None:
        g = gemini_image_findings(image_path)
        ok = g["error"] is None
        tool_calls.append(tool_entry(AGENT, "gemini_vision", ok, g.get("error") or g["prediction"]))
        result["primary"] = g
        if not ok:
            errors.append(f"{AGENT}: Gemini fallback also failed ({g['error']})")

    # Grad-CAM (only for CNN)
    if result["primary"] and result["primary"].get("source") == "local_cnn":
        try:
            result["heatmap_path"] = gradcam_heatmap(image_path)
            tool_calls.append(tool_entry(AGENT, "grad_cam", True, result["heatmap_path"]))
        except Exception as e:
            tool_calls.append(tool_entry(AGENT, "grad_cam", False, str(e)))
            errors.append(f"{AGENT}: Grad-CAM failed ({e})")

    return result, tool_calls, errors


def _second_pass(state: AgentState):
    tool_calls, errors = [], []
    result = dict(state.get("image_result") or {})
    focus = (
        "The local classifier and the clinical picture disagree. "
        f"Clinical summary: {state.get('symptoms', '')[:300]}. "
        "Look carefully for consolidation, infiltrates or effusion, and say 'unclear' if resolution prevents judgment."
    )
    g = gemini_image_findings(state["image_path"], extra_context=focus)
    ok = g["error"] is None
    tool_calls.append(tool_entry(AGENT, "gemini_vision", ok, g.get("error") or g["prediction"]))
    if not ok:
        errors.append(f"{AGENT}: second image analysis failed ({g['error']})")
    result["second_opinion"] = g
    result["second_opinion_done"] = True
    return result, tool_calls, errors


def image_agent_node(state: AgentState) -> dict:
    start = time.time()

    if not state.get("plan", {}).get("run_image"):
        return {
            "image_result": {"skipped": True, "reason": "no image provided"},
            "trace": [trace_entry(AGENT, "skipped (no image)", start)],
        }

    if state.get("second_image_requested"):
        result, tool_calls, errors = _second_pass(state)
        msg = f"second opinion: {result['second_opinion']['prediction']}"
        return {
            "image_result": result,
            "second_image_requested": False,
            "trace": [trace_entry(AGENT, msg, start)],
            "tool_calls": tool_calls,
            "errors": errors,
        }

    result, tool_calls, errors = _first_pass(state)
    p = result["primary"]
    msg = f"primary={p['prediction']} conf={p['confidence']} source={p['source']}"
    return {
        "image_result": result,
        "trace": [trace_entry(AGENT, msg, start)],
        "tool_calls": tool_calls,
        "errors": errors,
    }


if __name__ == "__main__":
    import json
    import config
    from agents.state import load_case, make_initial_state

    state = make_initial_state(load_case(str(config.DATA_DIR / "cases" / "C04.json")))
    state["plan"] = {"run_image": True}

    print("===== First pass (C04) =====")
    out1 = image_agent_node(state)
    print(json.dumps(out1["image_result"], indent=2))
    print("Trace:", out1["trace"])

    print("\n===== Second pass (C04) =====")
    state["image_result"] = out1["image_result"]
    state["second_image_requested"] = True
    out2 = image_agent_node(state)
    print(json.dumps(out2["image_result"]["second_opinion"], indent=2))
    print("second_image_requested now:", out2["second_image_requested"])
    print("Tool calls:", out2["tool_calls"])