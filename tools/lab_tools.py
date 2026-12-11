import json

import pandas as pd

import config

REFERENCE_PATH = config.DATA_DIR / "reference_ranges.csv"

# Educational default reference ranges (adult, generic). Used only when the case does not supply its own.
DEFAULT_RANGES = [
    {"test": "wbc", "display": "WBC", "unit": "x10^9/L", "low": 4.0, "high": 11.0},
    {"test": "neutrophils", "display": "Neutrophils", "unit": "%", "low": 40.0, "high": 75.0},
    {"test": "lymphocytes", "display": "Lymphocytes", "unit": "%", "low": 20.0, "high": 45.0},
    {"test": "hemoglobin", "display": "Hemoglobin", "unit": "g/dL", "low": 12.0, "high": 17.5},
    {"test": "platelets", "display": "Platelets", "unit": "x10^9/L", "low": 150.0, "high": 450.0},
    {"test": "crp", "display": "CRP", "unit": "mg/L", "low": 0.0, "high": 10.0},
    {"test": "procalcitonin", "display": "Procalcitonin", "unit": "ng/mL", "low": 0.0, "high": 0.5},
    {"test": "esr", "display": "ESR", "unit": "mm/hr", "low": 0.0, "high": 20.0},
    {"test": "glucose", "display": "Glucose (random)", "unit": "mg/dL", "low": 70.0, "high": 140.0},
    {"test": "creatinine", "display": "Creatinine", "unit": "mg/dL", "low": 0.6, "high": 1.3},
    {"test": "sodium", "display": "Sodium", "unit": "mmol/L", "low": 135.0, "high": 145.0},
    {"test": "potassium", "display": "Potassium", "unit": "mmol/L", "low": 3.5, "high": 5.1},
    {"test": "lactate", "display": "Lactate", "unit": "mmol/L", "low": 0.5, "high": 2.0},
]

ALIASES = {
    "white blood cells": "wbc", "white blood cell count": "wbc", "leukocytes": "wbc", "tlc": "wbc",
    "neut": "neutrophils", "neutrophil": "neutrophils",
    "lymph": "lymphocytes", "lymphocyte": "lymphocytes",
    "hb": "hemoglobin", "hgb": "hemoglobin", "haemoglobin": "hemoglobin",
    "plt": "platelets", "platelet": "platelets", "platelet count": "platelets",
    "c-reactive protein": "crp", "c reactive protein": "crp",
    "pct": "procalcitonin",
    "blood glucose": "glucose", "rbs": "glucose",
    "cr": "creatinine", "creat": "creatinine",
    "na": "sodium", "k": "potassium",
}


def _normalize_name(name: str) -> str:
    key = str(name).strip().lower()
    return ALIASES.get(key, key)


def load_reference_ranges() -> pd.DataFrame:
    if not REFERENCE_PATH.exists():
        pd.DataFrame(DEFAULT_RANGES).to_csv(REFERENCE_PATH, index=False)
    df = pd.read_csv(REFERENCE_PATH)
    df["test"] = df["test"].apply(_normalize_name)
    return df


def _severity(value: float, low: float, high: float) -> str:
    width = high - low if high > low else max(abs(high), 1.0)
    if value < low:
        dev = (low - value) / width
    elif value > high:
        dev = (value - high) / width
    else:
        return "none"
    if dev < 0.25:
        return "mild"
    if dev < 1.0:
        return "moderate"
    return "marked"


def flag_labs(lab_values: dict, supplied_ranges: list = None) -> dict:
    """
    lab_values: {"WBC": 15.2, "CRP": 48, ...}
    supplied_ranges: optional list of {"test","low","high","unit"} provided with the case.
                     These take priority over the default table.
    """
    ref_df = load_reference_ranges()
    ref = {row["test"]: row for _, row in ref_df.iterrows()}

    if supplied_ranges:
        for r in supplied_ranges:
            t = _normalize_name(r["test"])
            ref[t] = {
                "test": t,
                "display": r.get("display", r["test"]),
                "unit": r.get("unit", ""),
                "low": float(r["low"]),
                "high": float(r["high"]),
                "range_source": "supplied",
            }

    rows = []
    for raw_name, raw_value in lab_values.items():
        t = _normalize_name(raw_name)
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            rows.append({"test": raw_name, "value": raw_value, "unit": "", "low": None, "high": None,
                         "status": "INVALID", "severity": "n/a", "range_source": "n/a"})
            continue

        if t not in ref:
            rows.append({"test": raw_name, "value": value, "unit": "", "low": None, "high": None,
                         "status": "UNKNOWN", "severity": "n/a", "range_source": "none"})
            continue

        r = ref[t]
        low, high = float(r["low"]), float(r["high"])
        if value < low:
            status = "LOW"
        elif value > high:
            status = "HIGH"
        else:
            status = "NORMAL"

        rows.append({
            "test": r.get("display", raw_name),
            "value": value,
            "unit": r.get("unit", ""),
            "low": low,
            "high": high,
            "status": status,
            "severity": _severity(value, low, high),
            "range_source": r.get("range_source", "default"),
        })

    df = pd.DataFrame(rows)
    abnormal = df[df["status"].isin(["LOW", "HIGH"])] if not df.empty else df

    return {
        "table": df.to_dict(orient="records"),
        "abnormal": abnormal.to_dict(orient="records"),
        "n_tests": int(len(df)),
        "n_abnormal": int(len(abnormal)),
        "n_unknown": int((df["status"] == "UNKNOWN").sum()) if not df.empty else 0,
    }


if __name__ == "__main__":
    case_labs = {
        "WBC": 15.8,
        "Neutrophils": 82,
        "Lymphocytes": 12,
        "Hb": 13.1,
        "PLT": 310,
        "CRP": 64,
        "PCT": 1.2,
        "Ferritin": 250,
        "Sodium": "abc",
    }

    print("=== Default ranges ===")
    result = flag_labs(case_labs)
    print(pd.DataFrame(result["table"]).to_string(index=False))
    print(f"\nTests: {result['n_tests']} | Abnormal: {result['n_abnormal']} | Unknown: {result['n_unknown']}")

    print("\n=== With supplied range for WBC (pediatric) ===")
    supplied = [{"test": "WBC", "low": 5.0, "high": 17.0, "unit": "x10^9/L"}]
    result2 = flag_labs({"WBC": 15.8}, supplied_ranges=supplied)
    print(json.dumps(result2["table"], indent=2))