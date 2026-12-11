import json
import time
import hashlib
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from google import genai
from google.genai import types

import config

# ===== Metrics =====
METRICS = {
    "llm_calls": 0,
    "llm_success": 0,
    "llm_failures": 0,
    "cache_hits": 0,
    "fallback_used": 0,
    "json_parse_retries": 0,
    "total_tokens": 0,
    "total_latency_sec": 0.0,
}


def reset_metrics():
    for k in METRICS:
        METRICS[k] = 0.0 if k == "total_latency_sec" else 0


def get_metrics():
    return dict(METRICS)


# ===== Cache =====
def _cache_key(*parts) -> str:
    raw = "||".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str):
    path = config.CACHE_DIR / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _cache_set(key: str, value: dict):
    path = config.CACHE_DIR / f"{key}.json"
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _cache_delete(key: str):
    path = config.CACHE_DIR / f"{key}.json"
    if path.exists():
        path.unlink()


# ===== Groq (text reasoning) =====
def _groq_call(model: str, system: str, user: str, temperature: float):
    llm = ChatGroq(model=model, api_key=config.GROQ_API_KEY, temperature=temperature)
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    resp = llm.invoke(messages)
    tokens = 0
    if getattr(resp, "usage_metadata", None):
        tokens = resp.usage_metadata.get("total_tokens", 0)
    return resp.content, tokens


def groq_chat(system: str, user: str, temperature: float = 0.0, use_cache: bool = True) -> str:
    key = _cache_key("groq", config.GROQ_MODEL, system, user, temperature)
    if use_cache:
        cached = _cache_get(key)
        if cached is not None:
            METRICS["cache_hits"] += 1
            return cached["text"]

    models_to_try = [config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL]
    last_error = None

    for model_index, model in enumerate(models_to_try):
        for attempt in range(1, config.MAX_RETRIES + 1):
            METRICS["llm_calls"] += 1
            start = time.time()
            try:
                text, tokens = _groq_call(model, system, user, temperature)
                METRICS["total_latency_sec"] += time.time() - start
                METRICS["total_tokens"] += tokens
                if not text or not text.strip():
                    raise ValueError("empty response")
                METRICS["llm_success"] += 1
                if model_index > 0:
                    METRICS["fallback_used"] += 1
                if use_cache:
                    _cache_set(key, {"text": text})
                return text
            except Exception as e:
                METRICS["total_latency_sec"] += time.time() - start
                METRICS["llm_failures"] += 1
                last_error = e
                print(f"[groq_chat] model={model} attempt={attempt} failed: {e}")
                time.sleep(config.RETRY_DELAY_SECONDS * attempt)

    raise RuntimeError(f"groq_chat failed on all models: {last_error}")


def _extract_json(text: str) -> dict:
    clean = text.strip().replace("```json", "").replace("```", "").strip()
    start = clean.find("{")
    end = clean.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object found in response: {text[:300]}")
    return json.loads(clean[start:end + 1])


def groq_json(system: str, user: str, temperature: float = 0.0, use_cache: bool = True,
              max_parse_retries: int = 2) -> dict:
    system_json = system + "\n\nRespond ONLY with a valid JSON object. No markdown, no backticks, no extra text."
    last_error = None
    for attempt in range(max_parse_retries + 1):
        temp = temperature if attempt == 0 else min(1.0, temperature + 0.2 * attempt)
        text = groq_chat(system_json, user, temp, use_cache)
        try:
            return _extract_json(text)
        except Exception as e:
            last_error = e
            METRICS["json_parse_retries"] += 1
            # Remove the bad response from cache so it is not reused
            _cache_delete(_cache_key("groq", config.GROQ_MODEL, system_json, user, temp))
            print(f"[groq_json] parse attempt={attempt} failed: {e}")
    raise ValueError(f"groq_json failed to get valid JSON: {last_error}")


# ===== Gemini (multimodal) =====
_gemini_client = None


def _get_gemini():
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _gemini_client


def gemini_vision(prompt: str, image_path: str = None, use_cache: bool = True) -> str:
    image_bytes = None
    mime_type = None
    if image_path:
        p = Path(image_path)
        image_bytes = p.read_bytes()
        ext = p.suffix.lower()
        mime_type = "image/png" if ext == ".png" else "image/jpeg"

    image_hash = hashlib.sha256(image_bytes).hexdigest() if image_bytes else "none"
    key = _cache_key("gemini", config.GEMINI_MODEL, prompt, image_hash)
    if use_cache:
        cached = _cache_get(key)
        if cached is not None:
            METRICS["cache_hits"] += 1
            return cached["text"]

    contents = []
    if image_bytes:
        contents.append(types.Part.from_bytes(data=image_bytes, mime_type=mime_type))
    contents.append(prompt)

    last_error = None
    for attempt in range(1, config.MAX_RETRIES + 1):
        METRICS["llm_calls"] += 1
        start = time.time()
        try:
            resp = _get_gemini().models.generate_content(model=config.GEMINI_MODEL, contents=contents)
            METRICS["total_latency_sec"] += time.time() - start
            if getattr(resp, "usage_metadata", None) and resp.usage_metadata.total_token_count:
                METRICS["total_tokens"] += resp.usage_metadata.total_token_count
            METRICS["llm_success"] += 1
            text = resp.text
            if use_cache:
                _cache_set(key, {"text": text})
            return text
        except Exception as e:
            METRICS["total_latency_sec"] += time.time() - start
            METRICS["llm_failures"] += 1
            last_error = e
            print(f"[gemini_vision] attempt={attempt} failed: {e}")
            time.sleep(config.RETRY_DELAY_SECONDS * attempt)

    raise RuntimeError(f"gemini_vision failed: {last_error}")


if __name__ == "__main__":
    reset_metrics()

    print("=== groq_chat (first call) ===")
    print(groq_chat("You are a helpful assistant.", "Say hello in 3 words."))

    print("\n=== groq_chat (same call -> cache) ===")
    print(groq_chat("You are a helpful assistant.", "Say hello in 3 words."))

    print("\n=== groq_json ===")
    print(groq_json("You extract data.", "Extract name and age: 'Ali is 25 years old.' Keys: name, age"))

    print("\n=== gemini_vision (text only) ===")
    print(gemini_vision("Say hello in 3 words."))

    print("\n=== Metrics ===")
    print(get_metrics())