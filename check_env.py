import os
from dotenv import load_dotenv

load_dotenv()

print("=== Imports ===")
modules = [
    "langgraph", "langchain_core", "langchain_groq", "google.genai",
    "torch", "torchvision", "medmnist", "pytorch_grad_cam", "sklearn",
    "pandas", "numpy", "PIL", "pypdf", "requests", "streamlit", "reportlab",
]
for m in modules:
    try:
        __import__(m)
        print(f"[OK]   {m}")
    except Exception as e:
        print(f"[FAIL] {m}: {e}")

print("\n=== Keys ===")
for k in ["GROQ_API_KEY", "GEMINI_API_KEY", "NCBI_EMAIL"]:
    print(f"{k}: {'SET' if os.getenv(k) else 'MISSING'}")

print("\n=== Groq test ===")
try:
    from langchain_groq import ChatGroq
    llm = ChatGroq(model="openai/gpt-oss-20b", api_key=os.getenv("GROQ_API_KEY"))
    print(llm.invoke("Reply with only: OK").content)
except Exception as e:
    print(f"[FAIL] {e}")

print("\n=== Gemini test ===")
try:
    from google import genai
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    r = client.models.generate_content(model="gemini-3.5-flash-lite", contents="Reply with only: OK")
    print(r.text)
except Exception as e:
    print(f"[FAIL] {e}")

print("\n=== PubMed test ===")
try:
    import requests
    r = requests.get(
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
        params={"db": "pubmed", "term": "pneumonia chest x-ray", "retmax": 3,
                "retmode": "json", "email": os.getenv("NCBI_EMAIL")},
        timeout=15,
    )
    print("PMIDs:", r.json()["esearchresult"]["idlist"])
except Exception as e:
    print(f"[FAIL] {e}")

print("\n=== Torch ===")
import torch
print("CUDA available:", torch.cuda.is_available())