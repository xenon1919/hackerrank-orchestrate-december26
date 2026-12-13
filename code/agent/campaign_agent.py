"""Multi-turn tool-calling Gemini campaign allocation agent with verification and trace logging."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from google.genai import types

from agent.prompts import SYSTEM_PROMPT, build_case_prompt
from config import AGENT_MAX_TURNS, AGENT_MODEL, AGENT_TEMPERATURE, TRACES_DIR, get_genai_client
from tools.db_tools import (
    get_ab_tests,
    get_campaign_ads_metadata,
    get_campaign_brief,
    get_case_performance,
    get_video_segments,
    lookup_delivery_extract,
    project_net_value,
)
from tools.media_inspector import inspect_media
from tools.usage_tracker import UsageTracker
from tools.verifier import verify_plan


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: locate outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _clean_number(val: float | int) -> int | float:
    f = float(val)
    if abs(f - round(f)) < 1e-6:
        return int(round(f))
    return round(f, 2)


def _normalize_plan(plan: dict[str, Any]) -> dict[str, Any]:
    out = dict(plan)
    if "unallocated_budget_usd" in out and out["unallocated_budget_usd"] is not None:
        out["unallocated_budget_usd"] = _clean_number(out["unallocated_budget_usd"])
    for a in out.get("allocations_json", []):
        if "allocation_usd" in a and a["allocation_usd"] is not None:
            a["allocation_usd"] = _clean_number(a["allocation_usd"])
    return out


def _call_with_retry(fn, max_retries: int = 4):
    delay = 1.5
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            retryable = any(
                tok in msg for tok in ("429", "503", "500", "rate", "quota", "timeout", "temporarily", "unavailable", "reset")
            )
            if attempt == max_retries - 1 or not retryable:
                raise
            time.sleep(delay)
            delay *= 2.0


def run_case(
    request_row: dict[str, Any],
    usage_tracker: UsageTracker | None = None,
    model: str = AGENT_MODEL,
    max_turns: int = AGENT_MAX_TURNS,
    save_trace: bool = True,
    traces_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the multi-turn tool-calling agent for a single marketing request row."""
    t0 = time.time()
    client = get_genai_client()

    case_id = request_row["case_id"]
    campaign_id = request_row["campaign_id"]
    as_of = request_row["as_of"]
    budget_usd = float(request_row["budget_usd"])
    objective = request_row["objective"]
    success_event = request_row["success_event"]
    sec_metric = request_row["secondary_metric"]
    sec_op = request_row["secondary_operator"]
    sec_lim = float(request_row["secondary_limit_pct"])
    ov = float(request_row["outcome_value_usd"]) if request_row.get("outcome_value_usd") else None
    ic = float(request_row["incentive_cost_usd"]) if request_row.get("incentive_cost_usd") else None

    # Pre-index campaign ads for media lookup
    ads_list = get_campaign_ads_metadata(campaign_id, include_peers=True)
    ad_by_id = {a["ad_id"]: a for a in ads_list}
    last_verified_plan: dict[str, Any] | None = None
    last_verification: dict[str, Any] | None = None

    # Define case-bound tools for Gemini function calling
    def tool_get_campaign_brief() -> dict[str, Any]:
        """Retrieve the client's campaign brief (goals, audience, qualifying outcome, budget, deadline)."""
        return get_campaign_brief(campaign_id)

    def tool_get_case_performance() -> dict[str, Any]:
        """Retrieve all scopes, deliveries, pooled primary & secondary metrics, and active/future ad limits at as_of."""
        return get_case_performance(
            case_id=case_id,
            as_of=as_of,
            success_event=success_event,
            secondary_metric=sec_metric,
            objective=objective,
            secondary_operator=sec_op,
            secondary_limit_pct=sec_lim,
            budget_usd=budget_usd,
            outcome_value_usd=ov,
            incentive_cost_usd=ic,
        )

    def tool_get_ab_tests() -> dict[str, Any]:
        """Retrieve completed A/B comparisons reported by as_of with pooled arm metrics and isolation details."""
        return get_ab_tests(
            case_id=case_id,
            campaign_id=campaign_id,
            as_of=as_of,
            success_event=success_event,
            secondary_metric=sec_metric,
            secondary_operator=sec_op,
            secondary_limit_pct=sec_lim,
            objective=objective,
        )

    def tool_get_video_segments() -> dict[str, Any]:
        """Retrieve timestamped video segment engagement metrics (reported_on <= as_of) for case deliveries."""
        return get_video_segments(case_id=case_id, as_of=as_of)

    def tool_get_ad_creatives(include_peers: bool = True) -> list[dict[str, Any]]:
        """Retrieve ad copy, CTA, and VLM visual/video breakdown for campaign ads (and optionally peer ads)."""
        rows = get_campaign_ads_metadata(campaign_id, include_peers=include_peers)
        enriched = []
        for a in rows:
            item = dict(a)
            if a.get("media_path"):
                item["media_analysis"] = inspect_media(
                    a["media_path"], question=None, usage_tracker=usage_tracker, case_id=case_id
                )
            else:
                item["media_analysis"] = {"media_type": "text_only"}
            enriched.append(item)
        return enriched

    def tool_lookup_delivery_extract(delivery_id: str) -> dict[str, Any]:
        """Inspect a specific delivery_id (even from an ineligible or peer scope) with all reports <= as_of."""
        return lookup_delivery_extract(delivery_id=delivery_id, as_of=as_of)

    def tool_inspect_media_live(ad_id: str, question: str) -> dict[str, Any]:
        """Ask the Gemini VLM a targeted visual/audio/timestamp question about a specific ad_id's image or video."""
        ad = ad_by_id.get(ad_id)
        if not ad:
            return {"error": f"Unknown ad_id {ad_id} for {campaign_id}"}
        if not ad.get("media_path"):
            return {"ad_id": ad_id, "note": "Ad is text-only; no media file attached."}
        return inspect_media(
            ad["media_path"], question=question, usage_tracker=usage_tracker, case_id=case_id
        )

    def tool_project_net_value(
        reservation_spend_usd: float,
        historical_qualifying_outcomes: int,
        historical_spend_usd: float,
        gross_contribution_per_outcome_usd: float,
        incentive_cost_per_outcome_usd: float = 0.0,
        floor_outcomes: bool = True,
    ) -> dict[str, Any]:
        """Project whole qualifying outcomes and net value after incentive and media spend."""
        return project_net_value(
            reservation_spend_usd=reservation_spend_usd,
            historical_qualifying_outcomes=historical_qualifying_outcomes,
            historical_spend_usd=historical_spend_usd,
            gross_contribution_per_outcome_usd=gross_contribution_per_outcome_usd,
            incentive_cost_per_outcome_usd=incentive_cost_per_outcome_usd,
            floor_outcomes=floor_outcomes,
        )

    def tool_verify_plan(plan_json: str) -> dict[str, Any]:
        """Validate your candidate plan JSON string against schema, caps, eligibility, metrics, and citations."""
        nonlocal last_verified_plan, last_verification
        try:
            parsed = json.loads(_strip_json_fences(plan_json))
        except json.JSONDecodeError as e:
            return {"valid": False, "errors": [f"Invalid JSON: {e}"], "warnings": []}
        res = verify_plan(request_row, parsed)
        if res["valid"]:
            last_verified_plan = parsed
        last_verification = res
        return res

    tool_registry = {
        "tool_get_campaign_brief": tool_get_campaign_brief,
        "tool_get_case_performance": tool_get_case_performance,
        "tool_get_ab_tests": tool_get_ab_tests,
        "tool_get_video_segments": tool_get_video_segments,
        "tool_get_ad_creatives": tool_get_ad_creatives,
        "tool_lookup_delivery_extract": tool_lookup_delivery_extract,
        "tool_inspect_media_live": tool_inspect_media_live,
        "tool_project_net_value": tool_project_net_value,
        "tool_verify_plan": tool_verify_plan,
    }
    tools_list = list(tool_registry.values())

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=AGENT_TEMPERATURE,
        tools=tools_list,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(thinking_budget=1024),
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=build_case_prompt(request_row))])
    ]

    trace_turns: list[dict[str, Any]] = []
    case_usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}
    final_plan: dict[str, Any] | None = None
    final_verification: dict[str, Any] | None = None

    for turn_idx in range(1, max_turns + 1):
        resp = _call_with_retry(
            lambda: client.models.generate_content(model=model, contents=contents, config=config)
        )
        if usage_tracker and getattr(resp, "usage_metadata", None):
            u = usage_tracker.record(
                phase="campaign_agent",
                model=model,
                case_id=case_id,
                usage_metadata=resp.usage_metadata,
                note=f"turn_{turn_idx}",
            )
            case_usage["calls"] += 1
            case_usage["input_tokens"] += u["input_tokens"]
            case_usage["output_tokens"] += u["output_tokens"]
            case_usage["total_tokens"] += u["total_tokens"]
            case_usage["cost_usd"] += u["cost_usd"]

        candidate = resp.candidates[0] if resp.candidates else None
        model_content = candidate.content if candidate else None
        if model_content is not None:
            contents.append(model_content)

        fn_calls = list(resp.function_calls or [])
        if fn_calls:
            fn_resp_parts: list[types.Part] = []
            turn_calls_log: list[dict[str, Any]] = []
            for fc in fn_calls:
                fname = fc.name
                fargs = dict(fc.args or {})
                fn = tool_registry.get(fname)
                if fn is None:
                    result: Any = {"error": f"Unknown tool `{fname}`"}
                else:
                    try:
                        result = fn(**fargs)
                    except Exception as exc:  # noqa: BLE001
                        result = {"error": f"Tool `{fname}` failed: {exc}"}
                turn_calls_log.append(
                    {
                        "name": fname,
                        "args": fargs if fname != "tool_verify_plan" else {"plan_json_len": len(str(fargs.get("plan_json", "")))},
                        "result_preview": result if fname in ("tool_verify_plan", "tool_project_net_value") else f"<{type(result).__name__}>",
                        "result": result,
                    }
                )
                fn_resp_parts.append(
                    types.Part.from_function_response(
                        name=fname,
                        response={"result": result},
                    )
                )
            trace_turns.append({"turn": turn_idx, "type": "tool_calls", "calls": turn_calls_log})
            contents.append(types.Content(role="user", parts=fn_resp_parts))
            continue

        # Model returned a text response
        raw_text = resp.text or ""
        trace_turns.append({"turn": turn_idx, "type": "assistant_text", "text": raw_text})

        try:
            parsed = json.loads(_strip_json_fences(raw_text))
        except json.JSONDecodeError as exc:
            if turn_idx < max_turns:
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=f"Your output was not valid JSON ({exc}). Return ONLY a valid JSON object matching the schema."
                            )
                        ],
                    )
                )
                continue
            break

        ver = verify_plan(request_row, parsed)
        final_verification = ver
        if ver["valid"]:
            final_plan = _normalize_plan(parsed)
            break

        if turn_idx < max_turns:
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                "Verification failed with these errors:\n"
                                + json.dumps(ver["errors"], indent=2)
                                + "\nFix every error, call `tool_verify_plan`, and return ONLY the corrected JSON object."
                            )
                        )
                    ],
                )
            )
        else:
            final_plan = _normalize_plan(parsed)

    # Fallback if the model validated via tool_verify_plan on an earlier turn but hit max_turns
    if final_plan is None and last_verified_plan is not None:
        final_plan = _normalize_plan(last_verified_plan)
        final_verification = last_verification

    elapsed = round(time.time() - t0, 2)
    trace_obj = {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "model": model,
        "as_of": as_of,
        "latency_sec": elapsed,
        "usage": case_usage,
        "turns": trace_turns,
        "verification": final_verification,
        "final_plan": final_plan,
    }
    if save_trace:
        tdir = traces_dir or TRACES_DIR
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"{case_id}.json").write_text(
            json.dumps(trace_obj, indent=2, ensure_ascii=False),
            encoding="utf-8",
            newline="\n",
        )

    return {
        "case_id": case_id,
        "plan": final_plan,
        "verification": final_verification,
        "usage": case_usage,
        "latency_sec": elapsed,
    }


def plan_to_csv_row(case_id: str, plan: dict[str, Any]) -> dict[str, Any]:
    """Convert a verified plan dict to a compact CSV row matching output.csv schema."""
    return {
        "case_id": case_id,
        "allocations_json": json.dumps(plan["allocations_json"], ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": _clean_number(plan["unallocated_budget_usd"]),
        "decision_metrics_json": json.dumps(plan["decision_metrics_json"], ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(
            plan["creative_recommendations_json"], ensure_ascii=False, separators=(",", ":")
        ),
        "comparisons_json": json.dumps(plan["comparisons_json"], ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(plan["evidence_refs_json"], ensure_ascii=False, separators=(",", ":")),
        "rationale": " ".join(str(plan["rationale"]).split()),
    }
