# Campaign Budget & Creative Allocation Agent (`code/`)

A multi-turn tool-using Gemini agent (`google-genai`) paired with a multimodal VLM creative inspector, deterministic plan verifier, and hybrid (deterministic + LLM-as-a-Judge) evaluator for **HackerRank Orchestrate · December 2026 ("Are the Campaigns Working?")**.

## Architecture

- **`config.py`**: Loads environment variables (`.env` at repo root or `code/.env`), dataset paths, model choices (`gemini-2.5-flash` by default), concurrency, and token pricing rates.
- **`tools/db_tools.py`**: Cutoff-aware (`<= as_of`) retrieval tools across the 30 campaign briefs and 8 SQLite databases (`case_scopes`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ad_limits`, `ab_tests`, `video_segment_metrics`, `ads`). Handles latest-snapshot reconciliation, multi-delivery pooling, active vs. future-effective `ad_limits`, and exact `net_value` projection math.
- **`tools/media_inspector.py`**: Native Gemini multimodal VLM inspector (`types.Part.from_bytes`) for the 60 `.jpg` images and 28 `.mp4` videos under `dataset/media/`. Extracts scene summaries, visual counts, on-screen text, audio transcripts, and `MM:SS–MM:SS` chronological segments into `cache/media_insights.json`, plus supports live targeted VLM queries (`tool_inspect_media_live`).
- **`tools/verifier.py`**: Deterministic audit checking JSON structure, budget reconciliation, scope eligibility, scope/ad spend caps, indivisible block constraints, secondary limit compliance, ground-truth metric values, and citation validity.
- **`agent/campaign_agent.py`**: Multi-turn Gemini tool-calling agent with automatic verification feedback loop and full per-case trace logging (`traces/<case_id>.json`).
- **`evaluation/main.py`**: Evaluates every case across Evidence, Reasoning, and Decision using deterministic SQLite/constraint audits plus a Gemini LLM judge, producing `evaluation/evaluation.md`.
- **`tools/usage_tracker.py`**: Thread-safe ledger recording exact `usage_metadata` token counts and estimated USD costs per call, generating `evaluation/usage_report.md`.

## Setup

```bash
pip install -r code/requirements.txt
cp code/.env.example .env
```

Edit `.env` with one of two auth routes (`config.get_genai_client()` picks whichever is configured):

- **Vertex AI (recommended)**: set `GOOGLE_GENAI_USE_VERTEXAI=true`, `GOOGLE_CLOUD_PROJECT=<your-gcp-project>`, `GOOGLE_CLOUD_LOCATION=us-central1`, and run `gcloud auth application-default login` once. Billed to your GCP project/credits with no per-day request cap.
- **Gemini Developer API key**: set `GEMINI_API_KEY=<your_key>` and leave `GOOGLE_GENAI_USE_VERTEXAI` unset/false. Subject to the free-tier daily request quota unless the key's project has Developer API billing (prepay) enabled.

## Reproducing `output.csv` and Evaluation Reports

Run from the repository root (`hackerrank-orchestrate-december26/`):

1. **Generate `output.csv` (500 scored requests), agent traces, and `evaluation/usage_report.md`**:
   ```bash
   python code/main.py
   ```
   *(Optional flags: `--sample` to benchmark on the 37 sample requests, `--concurrency 8`, `--resume` to reuse already-verified traces.)*

2. **Run the full evaluator and generate `evaluation/evaluation.md`**:
   ```bash
   python code/evaluation/main.py
   ```

## How Comparisons, Verification, and Reproducibility Work

- **A/B Comparisons (`ab_tests.sqlite`)**: `get_ab_tests` filters comparisons by `reported_on <= as_of`, pools deliveries per arm, computes primary and secondary metrics with limit checks, and exposes `changed_element` and `held_fixed` so the agent distinguishes isolated creative tests from confounded multi-variable tests and designs valid follow-up experiments (including test budget/deadline feasibility).
- **Evaluator**: Every case is checked deterministically against SQLite ground truth at `as_of`, scope/ad caps, and JSON contracts, and audited by a Gemini judge (`temperature=0.0`) checking evidence retrieval, creative/comparison reasoning, and decision optimality.
- **Reproducibility & Nondeterminism**: The agent runs at `temperature=0.1` (and evaluator at `temperature=0.0`) with deterministic tool outputs and deterministic post-generation verification (`verify_plan`), keeping numeric metrics and constraint compliance deterministic while minor phrasing variations in `rationale` or qualitative summaries may occur across runs.
