import math
import time

from agents.state import AgentState, trace_entry, tool_entry
from tools.lab_tools import flag_labs, _normalize_name
from tools.pdf_tools import parse_lab_pdf

AGENT = "lab_agent"
INFECTION_MARKERS = {"wbc", "neutrophils", "crp", "procalcitonin"}


def _clean_nan(records: list) -> list:
    cleaned = []
    for r in records:
        row = {}
        for k, v in r.items():
            if isinstance(v, float) and math.isnan(v):
                row[k] = None
            else:
                row[k] = v
        cleaned.append(row)
    return cleaned


def _infection_support(table: list) -> str:
    markers = [r for r in table if _normalize_name(r["test"]) in INFECTION_MARKERS
               and r["status"] in {"HIGH", "LOW", "NORMAL"}]
    if not markers:
        return "neutral"
    high = [r for r in markers if r["status"] == "HIGH"]
    if len(high) >= 2:
        return "supports"
    if len(high) == 0:
        return "against"
    return "neutral"


def lab_agent_node(state: AgentState) -> dict:
    start = time.time()

    if not state.get("plan", {}).get("run_lab"):
        return {
            "lab_result": {"skipped": True, "reason": "no labs provided"},
            "trace": [trace_entry(AGENT, "skipped (no labs)", start)],
        }

    tool_calls, errors = [], []
    labs = dict(state.get("labs") or {})
    supplied = list(state.get("supplied_ranges") or [])
    pdf_method = None

    if state.get("lab_report_pdf"):
        parsed = parse_lab_pdf(state["lab_report_pdf"])
        ok = parsed["error"] is None and bool(parsed["labs"])
        tool_calls.append(tool_entry(AGENT, "pdf_parser", ok, parsed.get("error") or parsed["method"]))
        if ok:
            labs.update(parsed["labs"])
            supplied.extend(parsed["supplied_ranges"])
            pdf_method = parsed["method"]
        else:
            errors.append(f"{AGENT}: PDF parsing failed ({parsed.get('error')})")

    if not labs:
        return {
            "lab_result": {"skipped": True, "reason": "no usable lab values"},
            "trace": [trace_entry(AGENT, "no usable lab values", start)],
            "tool_calls": tool_calls,
            "errors": errors,
        }

    try:
        flagged = flag_labs(labs, supplied_ranges=supplied)
        tool_calls.append(tool_entry(AGENT, "reference_range_calculator", True,
                                     f"{flagged['n_abnormal']} abnormal of {flagged['n_tests']}"))
    except Exception as e:
        tool_calls.append(tool_entry(AGENT, "reference_range_calculator", False, str(e)))
        errors.append(f"{AGENT}: flagging failed ({e})")
        return {
            "lab_result": {"skipped": True, "reason": f"flagging failed: {e}"},
            "trace": [trace_entry(AGENT, "flagging failed", start)],
            "tool_calls": tool_calls,
            "errors": errors,
        }

    table = _clean_nan(flagged["table"])
    abnormal = _clean_nan(flagged["abnormal"])
    result = {
        "table": table,
        "abnormal": abnormal,
        "n_tests": flagged["n_tests"],
        "n_abnormal": flagged["n_abnormal"],
        "n_unknown": flagged["n_unknown"],
        "pdf_method": pdf_method,
        "infection_marker_support": _infection_support(table),
    }

    msg = f"{result['n_abnormal']}/{result['n_tests']} abnormal, infection_support={result['infection_marker_support']}"
    return {
        "lab_result": result,
        "trace": [trace_entry(AGENT, msg, start)],
        "tool_calls": tool_calls,
        "errors": errors,
    }


if __name__ == "__main__":
    import config
    from agents.state import load_case, make_initial_state

    total, correct = 0, 0
    for i in range(1, 9):
        cid = f"C0{i}"
        case = load_case(str(config.DATA_DIR / "cases" / f"{cid}.json"))
        state = make_initial_state(case)
        state["plan"] = {"run_lab": bool(state["labs"]) or bool(state["lab_report_pdf"])}
        out = lab_agent_node(state)
        r = out["lab_result"]

        expected = {_normalize_name(k): v for k, v in case["ground_truth"]["lab_flags"].items()}
        predicted = {_normalize_name(row["test"]): row["status"] for row in r.get("table", [])}
        case_correct = sum(1 for k, v in expected.items() if predicted.get(k) == v)
        total += len(expected)
        correct += case_correct

        if r.get("skipped"):
            print(f"{cid}: skipped ({r['reason']})")
        else:
            print(f"{cid}: {r['n_abnormal']}/{r['n_tests']} abnormal | support={r['infection_marker_support']} "
                  f"| pdf={r['pdf_method']} | flags correct {case_correct}/{len(expected)}")

    print(f"\nLab flag accuracy: {correct}/{total} = {correct / total:.2%}")