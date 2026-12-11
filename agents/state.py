import json
import time
import operator
from pathlib import Path
from typing import TypedDict, Annotated, Optional

import config


class AgentState(TypedDict, total=False):
    # ===== Inputs =====
    case_id: str
    case_description: str
    image_path: Optional[str]
    symptoms: str
    history: str
    labs: dict
    supplied_ranges: list
    lab_report_pdf: Optional[str]
    ground_truth: dict

    # ===== Orchestrator =====
    plan: dict                 # which agents to run + reasons
    available_modalities: list

    # ===== Agent outputs =====
    image_result: dict
    clinical_result: dict
    lab_result: dict
    research_result: dict
    verification: dict
    report: dict

    # ===== Feedback loop =====
    verification_loops: int
    second_image_requested: bool
    targeted_query: Optional[str]
    abstain: bool

    # ===== Logs (merged across parallel branches) =====
    trace: Annotated[list, operator.add]
    tool_calls: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]


def trace_entry(agent: str, message: str, start_time: float) -> dict:
    return {
        "agent": agent,
        "message": message,
        "duration_sec": round(time.time() - start_time, 3),
    }


def tool_entry(agent: str, tool: str, success: bool, detail: str = "") -> dict:
    return {"agent": agent, "tool": tool, "success": success, "detail": detail[:300]}


def load_case(case_path: str) -> dict:
    return json.loads(Path(case_path).read_text(encoding="utf-8"))


def make_initial_state(case: dict) -> AgentState:
    image_path = case.get("image_path")
    if image_path:
        p = Path(image_path)
        if not p.is_absolute():
            p = config.BASE_DIR / p
        image_path = str(p)

    pdf_path = case.get("lab_report_pdf")
    if pdf_path:
        p = Path(pdf_path)
        if not p.is_absolute():
            p = config.BASE_DIR / p
        pdf_path = str(p)

    return AgentState(
        case_id=case.get("case_id", "custom"),
        case_description=case.get("description", ""),
        image_path=image_path,
        symptoms=case.get("symptoms", "") or "",
        history=case.get("history", "") or "",
        labs=case.get("labs", {}) or {},
        supplied_ranges=case.get("supplied_ranges", []) or [],
        lab_report_pdf=pdf_path,
        ground_truth=case.get("ground_truth", {}),
        plan={},
        available_modalities=[],
        image_result={},
        clinical_result={},
        lab_result={},
        research_result={},
        verification={},
        report={},
        verification_loops=0,
        second_image_requested=False,
        targeted_query=None,
        abstain=False,
        trace=[],
        tool_calls=[],
        errors=[],
    )


if __name__ == "__main__":
    case = load_case(str(config.DATA_DIR / "cases" / "C08.json"))
    state = make_initial_state(case)
    for k, v in state.items():
        if k == "ground_truth":
            continue
        print(f"{k:<22}: {v}")