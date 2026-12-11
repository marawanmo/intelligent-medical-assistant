import sys
import json
import shutil

import pandas as pd

import config
from agents.state import load_case
from graph import run_case
from baseline import run_baseline, verify_citations
from tools.lab_tools import _normalize_name

EVAL_DIR = config.OUTPUTS_DIR / "evaluation"
EVAL_DIR.mkdir(parents=True, exist_ok=True)
CASE_IDS = [f"C0{i}" for i in range(1, 9)]


def lab_accuracy(expected: dict, predicted: dict) -> tuple:
    exp = {_normalize_name(k): v for k, v in expected.items()}
    pred = {_normalize_name(k): str(v).upper() for k, v in predicted.items()}
    correct = sum(1 for k, v in exp.items() if pred.get(k) == v)
    return correct, len(exp)


def evaluate_multi_agent(case: dict) -> dict:
    s = run_case(case)
    gt = case["ground_truth"]
    report = s["report"]
    img = s.get("image_result") or {}
    primary = img.get("primary") or {}

    predicted_labs = {r["test"]: r["status"] for r in (s.get("lab_result") or {}).get("table", [])}
    lab_c, lab_n = lab_accuracy(gt["lab_flags"], predicted_labs)

    evidence = report.get("evidence", [])
    checks = verify_citations([{"pmid": e["pmid"], "title": e["title"]} for e in evidence])
    cit_valid = sum(1 for v in checks.values() if v["valid"])

    return {
        "system": "multi_agent",
        "case_id": case["case_id"],
        "image_true": gt["image_label"],
        "image_pred": primary.get("prediction"),
        "final_label": report["final_label"],
        "abstained": bool(s.get("abstain")),
        "expected_abstain": gt["expected_abstain"],
        "conflict_detected": bool((s.get("verification") or {}).get("conflicts")),
        "expected_conflict": gt["expected_conflict"],
        "lab_correct": lab_c,
        "lab_total": lab_n,
        "citations_valid": cit_valid,
        "citations_total": len(evidence),
        **s["run_metrics"],
    }


def evaluate_baseline(case: dict) -> dict:
    b = run_baseline(case)
    gt = case["ground_truth"]
    lab_c, lab_n = lab_accuracy(gt["lab_flags"], b["lab_flags"])
    return {
        "system": "baseline",
        "case_id": case["case_id"],
        "image_true": gt["image_label"],
        "image_pred": b["image_pred"],
        "final_label": b["final_label"],
        "abstained": b["abstain"],
        "expected_abstain": gt["expected_abstain"],
        "conflict_detected": None,
        "expected_conflict": gt["expected_conflict"],
        "lab_correct": lab_c,
        "lab_total": lab_n,
        "citations_valid": b["citations_valid"],
        "citations_total": b["citations_total"],
        **b["run_metrics"],
    }


def summarize(df: pd.DataFrame) -> dict:
    out = {}
    for system, g in df.groupby("system"):
        incomplete = g[g["expected_abstain"] == True]
        complete = g[g["expected_abstain"] == False]
        conflict = g[g["expected_conflict"] == True]
        with_image = g[g["image_true"].notna()]
        cit_total = int(g["citations_total"].sum())

        summary = {
            "case_image_accuracy": round(float((with_image["image_true"] == with_image["image_pred"]).mean()), 4),
            "lab_flag_accuracy": round(float(g["lab_correct"].sum() / max(g["lab_total"].sum(), 1)), 4),
            "citation_correctness": round(float(g["citations_valid"].sum() / cit_total), 4) if cit_total else None,
            "citations_total": cit_total,
            "abstention_on_incomplete": round(float(incomplete["abstained"].mean()), 4) if len(incomplete) else None,
            "false_abstention_on_complete": round(float(complete["abstained"].mean()), 4) if len(complete) else None,
            "avg_latency_sec": round(float(g["latency_sec"].mean()), 2),
            "avg_tokens": round(float(g["total_tokens"].mean()), 1),
            "avg_tool_calls": round(float(g["tool_calls"].mean()), 2),
            "avg_tool_call_success_rate": round(float(g["tool_call_success_rate"].mean()), 4),
            "avg_verification_loops": round(float(g["verification_loops"].mean()), 2),
        }
        if system == "multi_agent":
            summary["conflict_detection_rate"] = round(float(conflict["conflict_detected"].mean()), 4) if len(conflict) else None
        out[system] = summary

    cnn_metrics_path = config.OUTPUTS_DIR / "cnn_metrics.json"
    if cnn_metrics_path.exists():
        cnn = json.loads(cnn_metrics_path.read_text(encoding="utf-8"))
        out["image_classifier_test_set"] = {
            "macro_f1": round(cnn["test_macro_f1"], 4),
            "accuracy": round(cnn["test_accuracy"], 4),
        }
    return out


if __name__ == "__main__":
    if "--keep-cache" not in sys.argv:
        if config.CACHE_DIR.exists():
            shutil.rmtree(config.CACHE_DIR)
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print("Cache cleared for fair latency/token measurement.")

    rows = []
    for cid in CASE_IDS:
        case = load_case(str(config.DATA_DIR / "cases" / f"{cid}.json"))
        print(f"\n--- {cid}: multi-agent ---")
        rows.append(evaluate_multi_agent(case))
        print(f"--- {cid}: baseline ---")
        rows.append(evaluate_baseline(case))

    df = pd.DataFrame(rows)
    df.to_csv(EVAL_DIR / "results.csv", index=False)

    summary = summarize(df)
    (EVAL_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== Per-case results =====")
    cols = ["system", "case_id", "image_true", "image_pred", "final_label", "abstained", "expected_abstain",
            "conflict_detected", "lab_correct", "lab_total", "citations_valid", "citations_total",
            "latency_sec", "total_tokens"]
    print(df[cols].to_string(index=False))

    print("\n===== Summary =====")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved to {EVAL_DIR}")