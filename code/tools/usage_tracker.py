"""Token usage ledger and cost reporting for Gemini API calls."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import EVAL_DIR, TRACES_DIR, estimate_cost_usd


class UsageTracker:
    """Thread-safe recorder for per-call LLM/VLM token usage and estimated costs."""

    def __init__(self, ledger_path: Path | None = None) -> None:
        self.ledger_path = ledger_path or (TRACES_DIR / "usage_ledger.jsonl")
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def reset(self) -> None:
        """Clear the ledger at the start of a fresh full-dataset run."""
        with self._lock:
            if self.ledger_path.exists():
                self.ledger_path.unlink()

    def record(
        self,
        *,
        phase: str,
        model: str,
        case_id: str,
        usage_metadata: Any,
        note: str = "",
    ) -> dict[str, Any]:
        """Extract token counts from a Gemini response's usage_metadata and append to ledger."""
        input_tokens = int(getattr(usage_metadata, "prompt_token_count", 0) or 0)
        cand_tokens = int(getattr(usage_metadata, "candidates_token_count", 0) or 0)
        thought_tokens = int(getattr(usage_metadata, "thoughts_token_count", 0) or 0)
        cached_tokens = int(getattr(usage_metadata, "cached_content_token_count", 0) or 0)
        total_tokens = int(getattr(usage_metadata, "total_token_count", 0) or 0)
        output_tokens = cand_tokens + thought_tokens
        if total_tokens == 0:
            total_tokens = input_tokens + output_tokens
        cost = estimate_cost_usd(model, input_tokens, output_tokens)

        rec = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "model": model,
            "case_id": case_id,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "candidate_tokens": cand_tokens,
            "thought_tokens": thought_tokens,
            "cached_tokens": cached_tokens,
            "total_tokens": total_tokens,
            "cost_usd": round(cost, 8),
            "note": note,
        }
        with self._lock:
            with self.ledger_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def load_records(self) -> list[dict[str, Any]]:
        """Read all recorded API call entries from the ledger."""
        if not self.ledger_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self.ledger_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def write_usage_report(
        self,
        output_path: Path | None = None,
        *,
        num_requests: int = 500,
        include_phases: tuple[str, ...] | None = None,
        extra_ledger_paths: tuple[Path, ...] = (),
    ) -> Path:
        """Aggregate ledger entries and write evaluation/usage_report.md.

        `extra_ledger_paths` lets a second run (e.g. the evaluator) merge its own
        ledger into the same full-run cost report without mutating either file.
        """
        out = output_path or (EVAL_DIR / "usage_report.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = self.load_records()
        for extra_path in extra_ledger_paths:
            if extra_path.exists():
                with extra_path.open("r", encoding="utf-8") as f:
                    rows.extend(json.loads(line) for line in f if line.strip())
        if include_phases is not None:
            rows = [r for r in rows if r["phase"] in include_phases]

        by_model: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"calls": 0, "in": 0, "out": 0, "thought": 0, "total": 0, "cost": 0.0}
        )
        by_phase_model: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {"calls": 0, "in": 0, "out": 0, "thought": 0, "total": 0, "cost": 0.0}
        )
        grand = {"calls": 0, "in": 0, "out": 0, "thought": 0, "total": 0, "cost": 0.0}

        for r in rows:
            m = r["model"]
            ph = r["phase"]
            for bucket in (by_model[m], by_phase_model[(ph, m)], grand):
                bucket["calls"] += 1
                bucket["in"] += r["input_tokens"]
                bucket["out"] += r["output_tokens"]
                bucket["thought"] += r.get("thought_tokens", 0)
                bucket["total"] += r["total_tokens"]
                bucket["cost"] += r["cost_usd"]

        denom = max(num_requests, 1)
        avg_tokens = grand["total"] / denom
        avg_cost = grand["cost"] / denom

        lines = [
            "# Token Usage and Cost Report",
            "",
            f"- **Requests in Run**: {num_requests}",
            "- **Provider**: Google (Gemini API via `google-genai`)",
            f"- **Generated (UTC)**: {datetime.now(timezone.utc).isoformat()}",
            "",
            "## Overall Totals",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Total Model Calls | {grand['calls']:,} |",
            f"| Total Input Tokens | {grand['in']:,} |",
            f"| Total Output Tokens (incl. thinking) | {grand['out']:,} |",
            f"| Total Thinking Tokens | {grand['thought']:,} |",
            f"| Total Tokens | {grand['total']:,} |",
            f"| Average Tokens per Request | {avg_tokens:,.2f} |",
            f"| Estimated Total Cost (USD) | ${grand['cost']:.4f} |",
            f"| Estimated Cost per Request (USD) | ${avg_cost:.6f} |",
            "",
            "## Breakdown by Model",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens / Req | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for model, st in sorted(by_model.items()):
            lines.append(
                f"| Google | `{model}` | {st['calls']:,} | {st['in']:,} | {st['out']:,} | "
                f"{st['total']:,} | {st['total']/denom:,.2f} | ${st['cost']:.4f} |"
            )

        lines.extend(
            [
                "",
                "## Breakdown by Pipeline Phase",
                "",
                "| Phase | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for (phase, model), st in sorted(by_phase_model.items()):
            lines.append(
                f"| {phase} | `{model}` | {st['calls']:,} | {st['in']:,} | {st['out']:,} | "
                f"{st['total']:,} | ${st['cost']:.4f} |"
            )

        lines.extend(
            [
                "",
                "## Pricing Assumptions",
                "",
                "- `gemini-2.5-flash`: $0.30 / 1M input tokens, $2.50 / 1M output tokens (including thinking tokens).",
                "- `gemini-2.5-pro`: $1.25 / 1M input tokens, $10.00 / 1M output tokens (including thinking tokens).",
                "- Cost is computed per API call from actual `usage_metadata` token counts recorded during the run.",
                "",
            ]
        )
        out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
        return out
