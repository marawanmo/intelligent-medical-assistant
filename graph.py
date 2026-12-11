import time
import json

from langgraph.graph import StateGraph, START, END

import config
from agents.state import AgentState, load_case, make_initial_state
from agents.orchestrator import orchestrator_node
from agents.image_agent import image_agent_node
from agents.clinical_agent import clinical_agent_node
from agents.lab_agent import lab_agent_node
from agents.research_agent import research_agent_node
from agents.verifier_agent import verifier_agent_node
from agents.report_agent import report_agent_node
from tools.llm_client import reset_metrics, get_metrics
from tools.pubmed_tools import PUBMED_STATS


def route_after_verifier(state: AgentState) -> str:
    decision = (state.get("verification") or {}).get("decision")
    if decision == "request_second_analysis":
        return "image_reanalysis"
    return "report_agent"


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("image_agent", image_agent_node)
    builder.add_node("clinical_agent", clinical_agent_node)
    builder.add_node("lab_agent", lab_agent_node)
    builder.add_node("research_agent", research_agent_node)
    builder.add_node("verifier_agent", verifier_agent_node)
    builder.add_node("image_reanalysis", image_agent_node)
    builder.add_node("report_agent", report_agent_node)

    builder.add_edge(START, "orchestrator")

    # Parallel fan-out
    builder.add_edge("orchestrator", "image_agent")
    builder.add_edge("orchestrator", "clinical_agent")
    builder.add_edge("orchestrator", "lab_agent")

    # Join: research waits for all three
    builder.add_edge(["image_agent", "clinical_agent", "lab_agent"], "research_agent")

    builder.add_edge("research_agent", "verifier_agent")

    # Conditional routing + feedback loop
    builder.add_conditional_edges(
        "verifier_agent",
        route_after_verifier,
        {"image_reanalysis": "image_reanalysis", "report_agent": "report_agent"},
    )
    builder.add_edge("image_reanalysis", "research_agent")

    builder.add_edge("report_agent", END)
    return builder.compile()


APP = build_graph()


def run_case(case: dict) -> dict:
    reset_metrics()
    for k in PUBMED_STATS:
        PUBMED_STATS[k] = 0

    state = make_initial_state(case)
    start = time.time()
    final_state = APP.invoke(state, config={"recursion_limit": 40})
    latency = time.time() - start

    calls = final_state.get("tool_calls", [])
    n_ok = sum(1 for c in calls if c["success"])
    llm = get_metrics()

    final_state["run_metrics"] = {
        "latency_sec": round(latency, 2),
        "total_tokens": llm["total_tokens"],
        "llm_calls": llm["llm_calls"],
        "llm_cache_hits": llm["cache_hits"],
        "tool_calls": len(calls),
        "tool_call_success_rate": round(n_ok / len(calls), 4) if calls else 1.0,
        "pubmed_requests": PUBMED_STATS["calls"],
        "verification_loops": final_state.get("verification_loops", 0),
    }
    return final_state


if __name__ == "__main__":
    mermaid = APP.get_graph().draw_mermaid()
    graph_path = config.OUTPUTS_DIR / "graph.mmd"
    graph_path.write_text(mermaid, encoding="utf-8")
    print("Graph saved to:", graph_path)
    print(mermaid)

    case = load_case(str(config.DATA_DIR / "cases" / "C03.json"))
    result = run_case(case)

    print("\n===== C03 =====")
    print("Final:", result["report"]["final_label"], "| Confidence:", result["report"]["confidence_level"])
    print("Abstain:", result["abstain"])
    print("PDF:", result["report"]["pdf_path"])
    print("\nMetrics:", json.dumps(result["run_metrics"], indent=2))
    print("\nTrace:")
    for t in result["trace"]:
        print("  ", t["agent"], "->", t["message"])