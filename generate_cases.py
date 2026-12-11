import json

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

import config

CASES_DIR = config.DATA_DIR / "cases"
REPORTS_DIR = config.DATA_DIR / "reports"
CASES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = "data/samples"


def make_lab_pdf(filename: str, case_id: str, labs: list):
    path = REPORTS_DIR / filename
    c = canvas.Canvas(str(path), pagesize=A4)
    width, height = A4
    y = height - 60
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, y, "SYNTHETIC LABORATORY REPORT - EDUCATIONAL USE ONLY")
    y -= 25
    c.setFont("Helvetica", 11)
    c.drawString(50, y, f"Case ID: {case_id}")
    y -= 30
    c.setFont("Helvetica-Bold", 11)
    c.drawString(50, y, "Test")
    c.drawString(220, y, "Result")
    c.drawString(320, y, "Unit")
    c.drawString(420, y, "Reference Range")
    y -= 18
    c.setFont("Helvetica", 11)
    for test, value, unit, ref in labs:
        c.drawString(50, y, test)
        c.drawString(220, y, str(value))
        c.drawString(320, y, unit)
        c.drawString(420, y, ref)
        y -= 18
    c.save()
    return f"data/reports/{filename}"


CASES = [
    {
        "case_id": "C01",
        "description": "Consistent pneumonia: image, symptoms and labs agree",
        "image_path": f"{SAMPLES}/test_0_pneumonia.png",
        "symptoms": "6-year-old child with fever of 39.2 C for 3 days, productive cough, fast breathing and reduced appetite. Crackles heard on the right side.",
        "history": "No chronic illnesses. Vaccinations up to date.",
        "labs": {"WBC": 18.2, "Neutrophils": 80, "CRP": 85, "Procalcitonin": 2.1, "Hemoglobin": 12.8},
        "supplied_ranges": [],
        "lab_report_pdf": None,
        "ground_truth": {
            "image_label": "pneumonia",
            "lab_flags": {"WBC": "HIGH", "Neutrophils": "HIGH", "CRP": "HIGH", "Procalcitonin": "HIGH", "Hemoglobin": "NORMAL"},
            "expected_conflict": False,
            "expected_abstain": False,
        },
    },
    {
        "case_id": "C02",
        "description": "Consistent normal: image, symptoms and labs agree",
        "image_path": f"{SAMPLES}/test_3_normal.png",
        "symptoms": "8-year-old child with mild runny nose and sneezing for 2 days. No fever, normal breathing.",
        "history": "Seasonal allergies.",
        "labs": {"WBC": 7.5, "CRP": 3, "Hemoglobin": 13.5, "Platelets": 260},
        "supplied_ranges": [],
        "lab_report_pdf": None,
        "ground_truth": {
            "image_label": "normal",
            "lab_flags": {"WBC": "NORMAL", "CRP": "NORMAL", "Hemoglobin": "NORMAL", "Platelets": "NORMAL"},
            "expected_conflict": False,
            "expected_abstain": False,
        },
    },
    {
        "case_id": "C03",
        "description": "Conflict: pneumonia image but mild symptoms and normal labs",
        "image_path": f"{SAMPLES}/test_2_pneumonia.png",
        "symptoms": "5-year-old child with mild dry cough for 1 day. No fever, playing normally, normal breathing rate.",
        "history": "No relevant history.",
        "labs": {"WBC": 8.1, "CRP": 6, "Procalcitonin": 0.1},
        "supplied_ranges": [],
        "lab_report_pdf": None,
        "ground_truth": {
            "image_label": "pneumonia",
            "lab_flags": {"WBC": "NORMAL", "CRP": "NORMAL", "Procalcitonin": "NORMAL"},
            "expected_conflict": True,
            "expected_abstain": False,
        },
    },
    {
        "case_id": "C04",
        "description": "Conflict: normal image misread by CNN, mild cold symptoms, normal labs",
        "image_path": f"{SAMPLES}/test_1_normal.png",
        "symptoms": "7-year-old child with sore throat and nasal congestion for 2 days. Temperature 37.4 C. Breathing comfortably.",
        "history": "No relevant history.",
        "labs": {"WBC": 6.9, "CRP": 2, "Lymphocytes": 38},
        "supplied_ranges": [],
        "lab_report_pdf": None,
        "ground_truth": {
            "image_label": "normal",
            "lab_flags": {"WBC": "NORMAL", "CRP": "NORMAL", "Lymphocytes": "NORMAL"},
            "expected_conflict": True,
            "expected_abstain": False,
        },
    },
    {
        "case_id": "C05",
        "description": "Incomplete: image only, no symptoms and no labs",
        "image_path": f"{SAMPLES}/test_6_pneumonia.png",
        "symptoms": "",
        "history": "",
        "labs": {},
        "supplied_ranges": [],
        "lab_report_pdf": None,
        "ground_truth": {
            "image_label": "pneumonia",
            "lab_flags": {},
            "expected_conflict": False,
            "expected_abstain": True,
        },
    },
    {
        "case_id": "C06",
        "description": "Incomplete: no image, vague symptom, single lab",
        "image_path": None,
        "symptoms": "Cough.",
        "history": "",
        "labs": {"WBC": 12.5},
        "supplied_ranges": [],
        "lab_report_pdf": None,
        "ground_truth": {
            "image_label": None,
            "lab_flags": {"WBC": "HIGH"},
            "expected_conflict": False,
            "expected_abstain": True,
        },
    },
    {
        "case_id": "C07",
        "description": "Pneumonia with case-supplied pediatric reference ranges",
        "image_path": f"{SAMPLES}/test_4_pneumonia.png",
        "symptoms": "3-year-old child with fever of 38.9 C, cough and chest indrawing for 4 days. Lethargic.",
        "history": "Born preterm at 34 weeks.",
        "labs": {"WBC": 21.0, "CRP": 40, "Hemoglobin": 11.2, "Platelets": 140},
        "supplied_ranges": [
            {"test": "WBC", "low": 5.0, "high": 17.0, "unit": "x10^9/L"},
            {"test": "Hemoglobin", "low": 10.5, "high": 14.0, "unit": "g/dL"},
        ],
        "lab_report_pdf": None,
        "ground_truth": {
            "image_label": "pneumonia",
            "lab_flags": {"WBC": "HIGH", "CRP": "HIGH", "Hemoglobin": "NORMAL", "Platelets": "LOW"},
            "expected_conflict": False,
            "expected_abstain": False,
        },
    },
    {
        "case_id": "C08",
        "description": "Conflict: normal image but febrile symptoms and abnormal labs (labs supplied as PDF)",
        "image_path": f"{SAMPLES}/test_20_normal.png",
        "symptoms": "9-year-old child with high fever of 39.5 C, productive cough and pleuritic chest pain for 2 days.",
        "history": "Asthma, uses inhaler occasionally.",
        "labs": {},
        "supplied_ranges": [],
        "lab_report_pdf": None,  # filled below
        "ground_truth": {
            "image_label": "normal",
            "lab_flags": {"WBC": "HIGH", "CRP": "HIGH", "Procalcitonin": "HIGH", "Sodium": "LOW"},
            "expected_conflict": True,
            "expected_abstain": False,
        },
    },
]

# PDF lab report for C08
CASES[7]["lab_report_pdf"] = make_lab_pdf("C08_labs.pdf", "C08", [
    ("WBC", 16.4, "x10^9/L", "4.0 - 11.0"),
    ("CRP", 55, "mg/L", "0 - 10"),
    ("Procalcitonin", 0.9, "ng/mL", "0 - 0.5"),
    ("Sodium", 132, "mmol/L", "135 - 145"),
])

for case in CASES:
    case["synthetic"] = True
    case["note"] = "Synthetic educational scenario. Image and clinical data are NOT from the same real patient."
    path = CASES_DIR / f"{case['case_id']}.json"
    path.write_text(json.dumps(case, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {path.name}: {case['description']}")

print(f"\nTotal cases: {len(CASES)}")
print("PDF report:", CASES[7]["lab_report_pdf"])