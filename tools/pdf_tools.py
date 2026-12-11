import re
import json

from pypdf import PdfReader

from tools.llm_client import groq_json

LINE_PATTERN = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9 \-\(\)/]*?)\s+"
    r"(?P<value>-?\d+(?:\.\d+)?)\s+"
    r"(?:(?P<unit>[^\s\d][^\s]*)\s+)?"
    r"(?P<low>-?\d+(?:\.\d+)?)\s*-\s*(?P<high>-?\d+(?:\.\d+)?)\s*$"
)


def extract_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _regex_parse(text: str):
    labs, ranges = {}, []
    for line in text.splitlines():
        m = LINE_PATTERN.match(line)
        if not m:
            continue
        name = m.group("name").strip()
        labs[name] = float(m.group("value"))
        ranges.append({
            "test": name,
            "low": float(m.group("low")),
            "high": float(m.group("high")),
            "unit": m.group("unit") or "",
        })
    return labs, ranges


def _llm_parse(text: str):
    system = (
        "You extract laboratory results from report text. "
        'Return JSON: {"labs": [{"test": str, "value": number, "unit": str, "low": number|null, "high": number|null}]}. '
        "Only include tests with a numeric result. Do not invent values."
    )
    data = groq_json(system, text[:6000])
    labs, ranges = {}, []
    for item in data.get("labs", []):
        try:
            name = str(item["test"]).strip()
            labs[name] = float(item["value"])
            if item.get("low") is not None and item.get("high") is not None:
                ranges.append({"test": name, "low": float(item["low"]), "high": float(item["high"]),
                               "unit": item.get("unit", "")})
        except (KeyError, TypeError, ValueError):
            continue
    return labs, ranges


def parse_lab_pdf(pdf_path: str) -> dict:
    try:
        text = extract_pdf_text(pdf_path)
    except Exception as e:
        return {"labs": {}, "supplied_ranges": [], "method": "none", "error": f"PDF read failed: {e}"}

    labs, ranges = _regex_parse(text)
    if labs:
        return {"labs": labs, "supplied_ranges": ranges, "method": "regex", "error": None}

    if not text.strip():
        return {"labs": {}, "supplied_ranges": [], "method": "none", "error": "PDF has no extractable text"}

    try:
        labs, ranges = _llm_parse(text)
        return {"labs": labs, "supplied_ranges": ranges, "method": "llm_fallback", "error": None}
    except Exception as e:
        return {"labs": {}, "supplied_ranges": [], "method": "none", "error": f"LLM fallback failed: {e}"}


if __name__ == "__main__":
    pdf = "data/reports/C08_labs.pdf"

    print("=== Raw text ===")
    print(extract_pdf_text(pdf))

    print("\n=== Parsed ===")
    print(json.dumps(parse_lab_pdf(pdf), indent=2))