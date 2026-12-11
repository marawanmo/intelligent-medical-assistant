import time
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage

import config
from agents.state import AgentState, trace_entry, tool_entry
from tools.llm_client import groq_chat

AGENT = "report_agent"
REPORTS_OUT = config.OUTPUTS_DIR / "reports"
REPORTS_OUT.mkdir(parents=True, exist_ok=True)

SUMMARY_PROMPT = """You write the summary of an EDUCATIONAL assessment produced by an AI prototype using SYNTHETIC data.
Rules: no diagnosis, no treatment or medication advice, no new medical facts. Use cautious language
("pattern consistent with", "findings suggest"). If the status is abstain, explain why and what data is missing.
Write 3 to 5 sentences."""


def _summary_text(state: AgentState, v: dict) -> tuple:
    img = state.get("image_result") or {}
    cli = state.get("clinical_result") or {}
    lab = state.get("lab_result") or {}
    research = state.get("research_result") or {}
    facts = (
        f"Final status: {v.get('final_label')} (confidence: {v.get('confidence_level')})\n"
        f"Image primary: {(img.get('primary') or {}).get('prediction')} | second: {(img.get('second_opinion') or {}).get('prediction')}\n"
        f"Clinical pattern: {cli.get('clinical_pattern')} | support: {cli.get('pneumonia_support')}\n"
        f"Abnormal labs: {[f'{r['test']} {r['status']}' for r in lab.get('abnormal', [])]}\n"
        f"Evidence strength: {research.get('evidence_strength')}\n"
        f"Conflicts: {v.get('conflicts')}\nUncertainty: {v.get('uncertainty_notes')}"
    )
    try:
        return groq_chat(SUMMARY_PROMPT, facts).strip(), True, ""
    except Exception as e:
        return (f"Educational status: {v.get('final_label')} with {v.get('confidence_level')} confidence. "
                f"See sections below for details."), False, str(e)


def _build_pdf(report: dict, path: Path):
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    el = []
    el.append(Paragraph(f"Educational Assessment - Case {report['case_id']}", styles["Title"]))
    el.append(Paragraph(f"<font color='red'><b>{config.DISCLAIMER}</b></font>", styles["Normal"]))
    el.append(Paragraph("Synthetic scenario: image and clinical data are not from the same real patient.", styles["Italic"]))
    el.append(Spacer(1, 10))

    el.append(Paragraph("Result", styles["Heading2"]))
    el.append(Paragraph(f"<b>Status:</b> {report['final_label']} &nbsp; <b>Confidence:</b> {report['confidence_level']}",
                        styles["Normal"]))
    el.append(Paragraph(report["summary"], styles["Normal"]))
    el.append(Spacer(1, 8))

    el.append(Paragraph("Image Findings", styles["Heading2"]))
    for line in report["image_findings"]:
        el.append(Paragraph(f"- {line}", styles["Normal"]))
    if report.get("heatmap_path") and Path(report["heatmap_path"]).exists():
        el.append(Spacer(1, 4))
        el.append(RLImage(report["heatmap_path"], width=5 * cm, height=5 * cm))

    el.append(Paragraph("Clinical Findings", styles["Heading2"]))
    for line in report["clinical_findings"]:
        el.append(Paragraph(f"- {line}", styles["Normal"]))

    el.append(Paragraph("Laboratory Flags", styles["Heading2"]))
    if report["lab_table"]:
        data = [["Test", "Value", "Unit", "Range", "Status"]]
        for r in report["lab_table"]:
            rng = f"{r['low']} - {r['high']}" if r.get("low") is not None else "n/a"
            data.append([r["test"], str(r["value"]), r.get("unit") or "", rng, r["status"]])
        t = Table(data, hAlign="LEFT")
        style = [("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                 ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]
        for i, r in enumerate(report["lab_table"], start=1):
            if r["status"] in {"HIGH", "LOW"}:
                style.append(("TEXTCOLOR", (4, i), (4, i), colors.red))
        t.setStyle(TableStyle(style))
        el.append(t)
    else:
        el.append(Paragraph("No laboratory data.", styles["Normal"]))

    el.append(Paragraph("Evidence", styles["Heading2"]))
    if report["evidence"]:
        for e in report["evidence"]:
            el.append(Paragraph(
                f"[{e['relevance']}] <a href='{e['url']}' color='blue'>{e['title']} ({e['year']}) PMID {e['pmid']}</a>"
                f"<br/>{e['summary']}", styles["Normal"]))
            el.append(Spacer(1, 4))
    else:
        el.append(Paragraph("No evidence retrieved.", styles["Normal"]))

    el.append(Paragraph("Uncertainty and Verification", styles["Heading2"]))
    el.append(Paragraph(report["rationale"], styles["Normal"]))
    for n in report["conflicts"] + report["uncertainty_notes"]:
        el.append(Paragraph(f"- {n}", styles["Normal"]))

    doc.build(el)


def report_agent_node(state: AgentState) -> dict:
    start = time.time()
    tool_calls, errors = [], []
    v = state.get("verification") or {}
    img = state.get("image_result") or {}
    cli = state.get("clinical_result") or {}
    lab = state.get("lab_result") or {}
    research = state.get("research_result") or {}

    summary, ok, err = _summary_text(state, v)
    tool_calls.append(tool_entry(AGENT, "groq_llm", ok, err or "summary"))

    image_findings = []
    if img.get("skipped") or not img:
        image_findings.append("No image provided.")
    else:
        p = img.get("primary") or {}
        image_findings.append(f"Primary ({p.get('source')}): {p.get('prediction')} (confidence {p.get('confidence')})")
        if img.get("second_opinion"):
            s = img["second_opinion"]
            image_findings.append(f"Second analysis ({s.get('source')}): {s.get('prediction')} "
                                  f"(confidence {s.get('confidence')}, quality {s.get('image_quality')})")
            for o in s.get("observations", []):
                image_findings.append(f"Observation: {o}")

    clinical_findings = []
    if cli.get("skipped") or not cli:
        clinical_findings.append("Symptom information missing or insufficient.")
    else:
        clinical_findings.append(f"Pattern: {cli.get('clinical_pattern')} | Pneumonia support: {cli.get('pneumonia_support')}")
        if cli.get("symptoms"):
            clinical_findings.append(f"Symptoms: {', '.join(cli['symptoms'])}")
        if cli.get("danger_signs"):
            clinical_findings.append(f"Danger signs: {', '.join(cli['danger_signs'])}")
        if cli.get("reasoning"):
            clinical_findings.append(cli["reasoning"])

    report = {
        "case_id": state.get("case_id"),
        "disclaimer": config.DISCLAIMER,
        "final_label": v.get("final_label", "abstain"),
        "confidence_level": v.get("confidence_level", "none"),
        "abstain": state.get("abstain", False),
        "summary": summary,
        "image_findings": image_findings,
        "heatmap_path": img.get("heatmap_path"),
        "clinical_findings": clinical_findings,
        "lab_table": lab.get("table", []),
        "evidence": research.get("evidence", []),
        "evidence_strength": research.get("evidence_strength"),
        "rationale": v.get("rationale", ""),
        "conflicts": v.get("conflicts", []),
        "uncertainty_notes": v.get("uncertainty_notes", []),
        "verification_loops": state.get("verification_loops", 0),
    }

    pdf_path = REPORTS_OUT / f"{report['case_id']}_report.pdf"
    try:
        _build_pdf(report, pdf_path)
        report["pdf_path"] = str(pdf_path)
        tool_calls.append(tool_entry(AGENT, "reportlab_pdf", True, str(pdf_path)))
    except Exception as e:
        report["pdf_path"] = None
        tool_calls.append(tool_entry(AGENT, "reportlab_pdf", False, str(e)))
        errors.append(f"{AGENT}: PDF build failed ({e})")

    return {
        "report": report,
        "trace": [trace_entry(AGENT, f"report built: {report['final_label']}", start)],
        "tool_calls": tool_calls,
        "errors": errors,
    }


if __name__ == "__main__":
    from agents.state import load_case, make_initial_state
    from agents.orchestrator import orchestrator_node
    from agents.image_agent import image_agent_node
    from agents.clinical_agent import clinical_agent_node
    from agents.lab_agent import lab_agent_node
    from agents.research_agent import research_agent_node
    from agents.verifier_agent import verifier_agent_node

    def apply(state, update):
        for k, v in update.items():
            if k in {"trace", "tool_calls", "errors"}:
                state[k] = state.get(k, []) + v
            else:
                state[k] = v

    state = make_initial_state(load_case(str(config.DATA_DIR / "cases" / "C08.json")))
    for node in [orchestrator_node, image_agent_node, clinical_agent_node, lab_agent_node,
                 research_agent_node, verifier_agent_node]:
        apply(state, node(state))
    while state["verification"]["decision"] == "request_second_analysis":
        for node in [image_agent_node, research_agent_node, verifier_agent_node]:
            apply(state, node(state))
    apply(state, report_agent_node(state))

    r = state["report"]
    print("Final:", r["final_label"], "| Confidence:", r["confidence_level"], "| Loops:", r["verification_loops"])
    print("\nSummary:\n", r["summary"])
    print("\nPDF:", r["pdf_path"])
    print("\nTrace:")
    for t in state["trace"]:
        print("  ", t["agent"], "->", t["message"])