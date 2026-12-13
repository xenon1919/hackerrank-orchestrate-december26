"""Configuration, paths, model settings, and pricing for the campaign agent and evaluator."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
CACHE_DIR = CODE_DIR / "cache"
TRACES_DIR = CODE_DIR / "traces"
EVAL_DIR = CODE_DIR / "evaluation"

# Load .env from repo root or code/ without overwriting already-exported env vars.
load_dotenv(REPO_ROOT / ".env", override=False)
load_dotenv(CODE_DIR / ".env", override=False)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
AGENT_MODEL = os.getenv("GEMINI_AGENT_MODEL", "gemini-2.5-flash")
MEDIA_MODEL = os.getenv("GEMINI_MEDIA_MODEL", "gemini-2.5-flash")
EVAL_MODEL = os.getenv("GEMINI_EVAL_MODEL", "gemini-2.5-flash")

# Vertex AI routing: when set, the Gemini client authenticates via Application
# Default Credentials against a GCP project/location instead of an API key.
USE_VERTEXAI = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "false").lower() in ("1", "true", "yes")
VERTEX_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "")
VERTEX_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")


def get_genai_client():
    """Build a google-genai Client, routed to Vertex AI or the Developer API per env config."""
    from google import genai

    if USE_VERTEXAI:
        if not VERTEX_PROJECT:
            raise RuntimeError(
                "GOOGLE_GENAI_USE_VERTEXAI is set but GOOGLE_CLOUD_PROJECT is not. "
                "Add it to .env in the repository root or code/.env."
            )
        return genai.Client(vertexai=True, project=VERTEX_PROJECT, location=VERTEX_LOCATION)
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to .env in the repository root or code/.env."
        )
    return genai.Client(api_key=GEMINI_API_KEY)

AGENT_CONCURRENCY = int(os.getenv("AGENT_CONCURRENCY", "8"))
AGENT_MAX_TURNS = int(os.getenv("AGENT_MAX_TURNS", "7"))
AGENT_TEMPERATURE = float(os.getenv("AGENT_TEMPERATURE", "0.1"))

# Standard Gemini API pricing (USD per 1M tokens)
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a Gemini API call given input and output token counts."""
    rates = MODEL_PRICING_PER_1M.get(model)
    if rates is None:
        # Match prefix if a pinned version suffix is used.
        for prefix, r in MODEL_PRICING_PER_1M.items():
            if model.startswith(prefix):
                rates = r
                break
    if rates is None:
        rates = {"input": 0.30, "output": 2.50}
    return (input_tokens / 1_000_000.0) * rates["input"] + (
        output_tokens / 1_000_000.0
    ) * rates["output"]
