import json
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from agents.state import load_case
from graph import run_case

st.set_page_config(page_title="Intelligent Medical Assistant (Educational)", page_icon="🩺", layout="wide")

UPLOAD_DIR = config.OUTPUTS_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CASES_DIR = config.DATA_DIR / "cases"
EVAL_DIR = config.OUTPUTS_DIR / "evaluation"

st.title("🩺 Intelligent Medical Assistant")
st.error(f"⚠️ {config.DISCLAIMER}")

# ===================== Sidebar: input =====================
st.sidebar.header("Input")
mode = st.sidebar.radio("Source", ["Synthetic case", "Custom input"])

case = None

if mode == "Synthetic case":
    case_files = sorted(CASES_DIR.glob("*.json"))
    options = {f.stem: f for f in case_files}
    selected = st.sidebar.selectbox("Case", list(options.keys()))
    case = load_case(str(options[selected]))
    st.sidebar.caption(case.get("description", ""))

    with st.expander("Case input", expanded=False):
        st.write("**Symptoms:**", case.get("symptoms") or "_none_")
        st.write("**History:**", case.get("history") or "_none_")
        st.write("**Labs:**", case.get("labs") or "_none_")
        if case.get("lab_report_pdf"):
            st.write("**Lab report PDF:**", case["lab_report_pdf"])
        if case.get("image_path"):
            st.image(str(config.BASE_DIR / case["image_path"]), caption="Input image", width=200)
        st.caption(case.get("note", ""))

else:
    image_file = st.sidebar.file_uploader("Chest X-ray image", type=["png", "jpg", "jpeg"])
    symptoms = st.sidebar.text_area("Symptoms", height=120)
    history = st.sidebar.text_area("History", height=80)
    pdf_file = st.sidebar.file_uploader("Lab report PDF (optional)", type=["pdf"])

    st.sidebar.write("Lab values (optional)")
    default_labs = pd.DataFrame({"test": ["WBC", "CRP", "Procalcitonin"], "value": [None, None, None]})
    labs_df = st.sidebar.data_editor(default_labs, num_rows="dynamic", key="labs_editor")

    image_path = None
    if image_file is not None:
        image_path = UPLOAD_DIR / image_file.name
        image_path.write_bytes(image_file.getbuffer())

    pdf_path = None
    if pdf_file is not None:
        pdf_path = UPLOAD_DIR / pdf_file.name
        pdf_path.write_bytes(pdf_file.getbuffer())

    labs = {}
    for _, row in labs_df.iterrows():
        if str(row["test"]).strip() and pd.notna(row["value"]) and str(row["value"]).strip() != "":
            labs[str(row["test"]).strip()] = row["value"]

    case = {
        "case_id": "custom",
        "description": "Custom user input (educational)",
        "image_path": str(image_path) if image_path else None,
        "symptoms": symptoms,
        "history": history,
        "labs": labs,
        "supplied_ranges": [],
        "lab_report_pdf": str(pdf_path) if pdf_path else None,
        "ground_truth": {},
    }

run = st.sidebar.button("▶ Run assessment", type="primary", width="stretch")

if run:
    with st.spinner("Agents are working: orchestrator → image / clinical / lab → research → verification → report ..."):
        try:
            st.session_state["result"] = run_case(case)
        except Exception as e:
            st.session_state["result"] = None
            st.exception(e)

result = st.session_state.get("result")

# ===================== Tabs =====================
tabs = st.tabs(["Summary", "Image", "Labs", "Evidence", "Verification", "Agent trace", "Evaluation"])

if result:
    report = result["report"]
    v = result.get("verification") or {}

    # ----- Summary -----
    with tabs[0]:
        label = report["final_label"]
        if label == "abstain":
            st.warning("**Status: ABSTAIN** — the system did not reach a conclusion.")
        elif label.startswith("no"):
            st.success(f"**Status:** {label}")
        else:
            st.info(f"**Status:** {label}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Confidence", report["confidence_level"])
        c2.metric("Verification loops", report["verification_loops"])
        c3.metric("Evidence strength", report.get("evidence_strength") or "n/a")
        c4.metric("Latency (s)", result["run_metrics"]["latency_sec"])

        st.subheader("Summary")
        st.write(report["summary"])

        if report.get("pdf_path") and Path(report["pdf_path"]).exists():
            with open(report["pdf_path"], "rb") as f:
                st.download_button("⬇ Download PDF report", f, file_name=Path(report["pdf_path"]).name,
                                   mime="application/pdf")

    # ----- Image -----
    with tabs[1]:
        img = result.get("image_result") or {}
        if img.get("skipped") or not img:
            st.info("No image provided.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.image(result["image_path"], caption="Input image", width=256)
            with c2:
                if report.get("heatmap_path") and Path(report["heatmap_path"]).exists():
                    st.image(report["heatmap_path"], caption="Grad-CAM heatmap", width=256)
            for line in report["image_findings"]:
                st.write("•", line)
            with st.expander("Raw image agent output"):
                st.json(img)

    # ----- Labs -----
    with tabs[2]:
        if report["lab_table"]:
            lab_df = pd.DataFrame(report["lab_table"])

            def color_status(val):
                if val in ("HIGH", "LOW"):
                    return "color: red; font-weight: bold"
                if val == "NORMAL":
                    return "color: green"
                return "color: gray"

            st.dataframe(lab_df.style.map(color_status, subset=["status"]), width="stretch")
        else:
            st.info("No laboratory data.")

    # ----- Evidence -----
    with tabs[3]:
        research = result.get("research_result") or {}
        st.caption(f"Query: {research.get('query', '')}")
        if research.get("overall"):
            st.write(research["overall"])
        if report["evidence"]:
            for e in report["evidence"]:
                st.markdown(f"**[{e['relevance']}]** [{e['title']} ({e['year']}) — PMID {e['pmid']}]({e['url']})")
                if e.get("summary"):
                    st.caption(e["summary"])
        else:
            st.info("No evidence retrieved.")
        if len(research.get("rounds", [])) > 1:
            with st.expander(f"All research rounds ({len(research['rounds'])})"):
                for i, r in enumerate(research["rounds"], start=1):
                    st.write(f"**Round {i}:** {r['query']} → {len(r['evidence'])} articles, strength {r['evidence_strength']}")

    # ----- Verification -----
    with tabs[4]:
        st.write(f"**Status:** {v.get('status')}  |  **Decision:** {v.get('decision')}")
        st.write(report["rationale"])
        if report["conflicts"]:
            st.subheader("Conflicts")
            for c in report["conflicts"]:
                st.write("⚠️", c)
        if report["uncertainty_notes"]:
            st.subheader("Uncertainty notes")
            for n in report["uncertainty_notes"]:
                st.write("•", n)

    # ----- Agent trace -----
    with tabs[5]:
        st.subheader("Execution trace")
        st.dataframe(pd.DataFrame(result.get("trace", [])), width="stretch")
        st.subheader("Tool calls")
        st.dataframe(pd.DataFrame(result.get("tool_calls", [])), width="stretch")
        st.subheader("Run metrics")
        st.json(result["run_metrics"])
        if result.get("errors"):
            st.subheader("Errors / fallbacks")
            for e in result["errors"]:
                st.write("•", e)
else:
    with tabs[0]:
        st.info("Choose a case from the sidebar and press **Run assessment**.")

# ----- Evaluation (always available) -----
with tabs[6]:
    summary_path = EVAL_DIR / "summary.json"
    results_path = EVAL_DIR / "results.csv"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = []
        for system in ["multi_agent", "baseline"]:
            if system in summary:
                row = {"system": system}
                row.update(summary[system])
                rows.append(row)
        st.subheader("Multi-agent vs single-agent baseline")
        st.dataframe(pd.DataFrame(rows).set_index("system").T, width="stretch")
        if "image_classifier_test_set" in summary:
            st.write("**CNN on full test set:**", summary["image_classifier_test_set"])
        if results_path.exists():
            with st.expander("Per-case results"):
                st.dataframe(pd.read_csv(results_path), width="stretch")
    else:
        st.info("Run `python evaluate.py` first to generate evaluation results.")