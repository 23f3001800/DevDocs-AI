"""Inspect provider credit and model metadata without printing credentials."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def main():
    load_dotenv(ROOT / ".env", override=True)
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    headers = {"Authorization": f"Bearer {key}"}
    for endpoint in ("key", "credits"):
        response = requests.get(f"https://openrouter.ai/api/v1/{endpoint}", headers=headers, timeout=30)
        data = response.json().get("data", {})
        allowed = ("limit", "limit_remaining", "usage", "usage_daily", "is_free_tier", "rate_limit",
                   "total_credits", "total_usage")
        print(json.dumps({"provider": "openrouter", "endpoint": endpoint,
                          "status": response.status_code,
                          "data": {k: data[k] for k in allowed if k in data}}))
    model = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip()
    response = requests.get("https://openrouter.ai/api/v1/models", timeout=30)
    info = next((item for item in response.json().get("data", []) if item["id"] == model), {})
    print(json.dumps({"model": model, "pricing": info.get("pricing"),
                      "context_length": info.get("context_length")}))
    probe = requests.post("https://openrouter.ai/api/v1/chat/completions",
                          headers=headers, timeout=60, json={
                              "model": model, "max_tokens": 8,
                              "provider": {"allow_fallbacks": False},
                              "messages": [{"role": "user", "content": "Reply OK."}],
                          })
    payload = probe.json()
    print(json.dumps({"provider": "openrouter", "probe_status": probe.status_code,
                      "error_code": payload.get("error", {}).get("code"),
                      "model": payload.get("model"), "usage": payload.get("usage")}))
    gemini = os.environ.get("GOOGLE_API_KEY", "").strip()
    response = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                            headers={"x-goog-api-key": gemini}, timeout=30)
    print(json.dumps({"provider": "gemini", "models_status": response.status_code,
                      "configured_model": os.environ.get("GEMINI_MODEL"),
                      "quota": "Account-specific limits require AI Studio"}))


if __name__ == "__main__":
    main()
