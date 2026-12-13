"""End-to-end evaluator for the campaign allocation agent (deterministic audits + Gemini LLM judge)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import AGENT_CONCURRENCY, DATASET_DIR, EVAL_DIR, EVAL_MODEL, REPO_ROOT, TRACES_DIR, get_genai_client  # noqa: E402
from tools.db_tools import get_ab_tests, get_case_performance, get_video_segments  # noqa: E402
from tools.usage_tracker import UsageTracker  # noqa: E402
from tools.verifier import verify_plan  # noqa: E402

JUDGE_SYSTEM_PROMPT = """You are a strict marketing-analytics auditor evaluating an AI agent's campaign budget and creative plan.
You will be given:
1. The client's request (`question`, `as_of`, `decision_deadline`, `budget_usd`, `objective`, `secondary_metric`, `secondary_operator`, `secondary_limit_pct`).
2. Ground-truth cutoff-filtered evidence summary from SQLite (deliveries, pooled metrics, active/future ad limits, completed A/B tests, video segments). Each `performance_by_scope_ad` entry's nested `deliveries[].latest_outcomes`/`latest_secondary` objects list the REAL `outcome-report_*`/`secondary-report_*`/`delivery_*` IDs available for that ad/scope — check cited IDs against these nested records too, not just the top-level pooled fields, before calling an `evidence_refs_json` citation non-existent or fabricated. `looked_up_deliveries` lists any ineligible/peer `delivery_id` the agent explicitly looked up via `tool_lookup_delivery_extract`, which is also real, valid evidence.
3. The deterministic verification audit result.
4. The agent's trace tool-call summary and final JSON plan.

Evaluate across 3 criteria:
- **evidence**: Did the agent retrieve the client's brief and the relevant scope/performance/limit/comparison/creative/video records using only evidence available at `as_of`?
- **reasoning**: Do the calculated metrics, A/B test interpretations, creative recommendations/timestamps/copy/peer caveats, and proposed test design/cost/deadline feasibility follow logically from the evidence and directly answer the client's question?
- **decision**: Does the final allocation optimize the client's primary objective while respecting eligibility, scope/ad caps, indivisible constraints, budget reconciliation, and the secondary limit?

Return STRICT JSON with keys:
- `evidence_status`: "PASS" or "FAIL"
- `reasoning_status`: "PASS" or "FAIL"
- `decision_status`: "PASS" or "FAIL"
- `overall_verdict`: "PASS" or "WARN" or "FAIL"
- `reason`: concise 1-2 sentence verdict explanation referencing concrete metrics/caps/test details or any gap found.
"""


def _parse_csv_plan_row(row: dict[str, str]) -> dict[str, Any]:
    return {
        "allocations_json": json.loads(row["allocations_json"]),
        "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
        "decision_metrics_json": json.loads(row["decision_metrics_json"]),
        "creative_recommendations_json": json.loads(row["creative_recommendations_json"]),
        "comparisons_json": json.loads(row["comparisons_json"]),
        "evidence_refs_json": json.loads(row["evidence_refs_json"]),
        "rationale": row["rationale"],
    }


def _judge_with_retry(client: genai.Client, prompt: str, model: str) -> Any:
    delay = 1.5
    for attempt in range(4):
        try:
            return client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=JUDGE_SYSTEM_PROMPT,
                    temperature=0.0,
                    response_mime_type="application/json",
                    thinking_config=types.ThinkingConfig(thinking_budget=512),
                ),
            )
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).lower()
            if attempt == 3 or not any(
                t in msg for t in ("429", "503", "500", "rate", "quota", "timeout", "unavailable", "reset")
            ):
                raise
            time.sleep(delay)
            delay *= 2.0


def evaluate_case(
    req: dict[str, Any],
    plan: dict[str, Any],
    trace: dict[str, Any] | None,
    usage_tracker: UsageTracker | None = None,
    model: str = EVAL_MODEL,
    use_llm_judge: bool = True,
) -> dict[str, Any]:
    """Run deterministic and LLM-judge evaluation for one case."""
    case_id = req["case_id"]
    campaign_id = req["campaign_id"]
    as_of = req["as_of"]
    budget_usd = float(req["budget_usd"])
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_lim = float(req["secondary_limit_pct"])
    ov = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    ic = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else None

    det = verify_plan(req, plan)
    perf = get_case_performance(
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
    ab = get_ab_tests(
        case_id=case_id,
        campaign_id=campaign_id,
        as_of=as_of,
        success_event=success_event,
        secondary_metric=sec_metric,
        secondary_operator=sec_op,
        secondary_limit_pct=sec_lim,
        objective=objective,
    )
    vids = get_video_segments(case_id=case_id, as_of=as_of)

    # Trace tool-coverage audit
    tools_called: list[str] = []
    if trace:
        for t in trace.get("turns", []):
            if t.get("type") == "tool_calls":
                for c in t.get("calls", []):
                    tools_called.append(c["name"])
    # Capture any tool_lookup_delivery_extract results from the trace: these are real,
    # cutoff-valid evidence for ineligible/peer deliveries outside this case's own scope pool,
    # and the judge needs them to avoid flagging legitimate citations as fabricated.
    looked_up_deliveries: list[Any] = []
    if trace:
        for t in trace.get("turns", []):
            if t.get("type") == "tool_calls":
                for c in t.get("calls", []):
                    if c["name"] == "tool_lookup_delivery_extract" and isinstance(c.get("result"), dict):
                        looked_up_deliveries.append(c["result"])

    has_brief = "tool_get_campaign_brief" in tools_called
    has_perf = "tool_get_case_performance" in tools_called
    has_ab = "tool_get_ab_tests" in tools_called
    has_vid = "tool_get_video_segments" in tools_called

    det_evidence_ok = len(det["errors"]) == 0 and (trace is None or (has_brief and has_perf))
    if ab.get("ab_tests") and trace is not None and not has_ab:
        det_evidence_ok = False
    if vids.get("video_segments") and trace is not None and not has_vid:
        det_evidence_ok = False

    # Check if completed ab_tests in case scopes were represented in comparisons_json
    in_case_ab_ids = {c["comparison_id"] for c in ab.get("ab_tests", []) if c.get("matches_current_case_scopes")}
    cited_ab_ids = {c.get("comparison_id") for c in plan.get("comparisons_json", []) if c.get("status") == "analyzed"}

    llm_res: dict[str, Any] = {
        "evidence_status": "PASS" if det_evidence_ok else "FAIL",
        "reasoning_status": "PASS" if det["valid"] else "FAIL",
        "decision_status": "PASS" if det["valid"] else "FAIL",
        "overall_verdict": "PASS" if (det["valid"] and det_evidence_ok) else "FAIL",
        "reason": "Deterministic verification passed." if det["valid"] else "; ".join(det["errors"]),
    }

    if use_llm_judge:
        client = get_genai_client()
        # Compact ground-truth summary for judge
        gt_summary = {
            "scopes": [
                {
                    "scope_id": s["scope_id"],
                    "eligible": s["eligible"],
                    "region": s["region"],
                    "max_spend_usd": s["max_spend_usd"],
                }
                for s in perf.get("scopes", [])
            ],
            "performance_by_scope_ad": [
                {
                    "scope_id": p["scope_id"],
                    "ad_variant_id": p["ad_variant_id"],
                    "eligible": p["eligible"],
                    "pooled_spend_usd": p.get("pooled_spend_usd"),
                    "qualifying_outcomes": p.get("qualifying_outcomes"),
                    "primary": p.get("primary"),
                    "secondary": p.get("secondary"),
                    "active_ad_limit": p.get("active_ad_limit"),
                    "future_effective_ad_limits": p.get("future_effective_ad_limits"),
                    "effective_max_allocation_usd": p.get("effective_max_allocation_usd"),
                    "deliveries": p.get("deliveries"),
                }
                for p in perf.get("performance_by_scope_ad", [])
            ],
            "ab_tests_visible": ab.get("ab_tests", []),
            "video_segments_visible": vids.get("video_segments", []),
            "looked_up_deliveries": looked_up_deliveries,
        }
        judge_prompt = (
            f"Request:\n{json.dumps(req, ensure_ascii=False)}\n\n"
            f"Ground Truth Cutoff Evidence:\n{json.dumps(gt_summary, ensure_ascii=False)}\n\n"
            f"Deterministic Audit:\n{json.dumps(det, ensure_ascii=False)}\n\n"
            f"Agent Tools Called ({len(tools_called)}): {tools_called}\n\n"
            f"Agent Final Plan:\n{json.dumps(plan, ensure_ascii=False)}\n"
        )
        resp = _judge_with_retry(client, judge_prompt, model=model)
        if usage_tracker and getattr(resp, "usage_metadata", None):
            usage_tracker.record(
                phase="evaluator",
                model=model,
                case_id=case_id,
                usage_metadata=resp.usage_metadata,
                note="eval_judge",
            )
        try:
            parsed_j = json.loads(resp.text or "{}")
            for k in ("evidence_status", "reasoning_status", "decision_status", "overall_verdict", "reason"):
                if k in parsed_j:
                    llm_res[k] = parsed_j[k]
        except json.JSONDecodeError:
            pass

    # Deterministic guardrail: if deterministic verification failed, overall_verdict cannot be PASS.
    if not det["valid"]:
        llm_res["decision_status"] = "FAIL"
        llm_res["overall_verdict"] = "FAIL"
        llm_res["reason"] = f"Deterministic check failed: {'; '.join(det['errors'])}. {llm_res.get('reason', '')}"

    return {
        "case_id": case_id,
        "campaign_id": campaign_id,
        "objective": objective,
        "det_valid": det["valid"],
        "det_errors": det["errors"],
        "det_warnings": det["warnings"],
        "tools_called": tools_called,
        "in_case_ab_ids": sorted(in_case_ab_ids),
        "cited_ab_ids": sorted(x for x in cited_ab_ids if x),
        "evidence_status": llm_res["evidence_status"],
        "reasoning_status": llm_res["reasoning_status"],
        "decision_status": llm_res["decision_status"],
        "overall_verdict": llm_res["overall_verdict"],
        "reason": llm_res["reason"],
    }


def _compare_to_sample_ground_truth(
    pred_rows: dict[str, dict[str, Any]],
    sample_gt_path: Path,
) -> dict[str, Any]:
    with sample_gt_path.open("r", encoding="utf-8", newline="") as f:
        gt_rows = {r["case_id"]: _parse_csv_plan_row(r) for r in csv.DictReader(f)}

    exact_alloc = 0
    exact_unalloc = 0
    for cid, gt in gt_rows.items():
        pr = pred_rows.get(cid)
        if not pr:
            continue
        gt_a = sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in gt["allocations_json"])
        pr_a = sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in pr["allocations_json"])
        if gt_a == pr_a:
            exact_alloc += 1
        if abs(float(gt["unallocated_budget_usd"]) - float(pr["unallocated_budget_usd"])) < 1e-4:
            exact_unalloc += 1
    return {
        "total_sample": len(gt_rows),
        "exact_alloc_matches": exact_alloc,
        "exact_unalloc_matches": exact_unalloc,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate the campaign agent run.")
    parser.add_argument("--sample", action="store_true", help="Evaluate sample run against sample_marketing_requests.csv")
    parser.add_argument("--csv", type=str, default=None, help="Path to generated output CSV")
    parser.add_argument("--traces-dir", type=str, default=None, help="Path to agent traces directory")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate first N cases")
    parser.add_argument("--concurrency", type=int, default=AGENT_CONCURRENCY, help="Parallel worker count")
    parser.add_argument("--model", type=str, default=EVAL_MODEL, help="Gemini model for LLM judge")
    parser.add_argument("--no-llm-judge", action="store_true", help="Run deterministic checks only")
    args = parser.parse_args()

    req_path = DATASET_DIR / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    csv_path = Path(args.csv) if args.csv else (
        CODE_DIR / "sample_pred_output.csv" if args.sample else REPO_ROOT / "output.csv"
    )
    traces_dir = Path(args.traces_dir) if args.traces_dir else (
        (CODE_DIR / "traces_sample") if args.sample else TRACES_DIR
    )
    eval_out_path = EVAL_DIR / ("sample_evaluation.md" if args.sample else "evaluation.md")
    ledger_path = TRACES_DIR / ("sample_eval_ledger.jsonl" if args.sample else "eval_usage_ledger.jsonl")

    tracker = UsageTracker(ledger_path=ledger_path)
    if not args.limit:
        tracker.reset()

    with req_path.open("r", encoding="utf-8", newline="") as f:
        reqs = list(csv.DictReader(f))
    if args.limit is not None:
        reqs = reqs[: args.limit]

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        pred_map = {r["case_id"]: _parse_csv_plan_row(r) for r in csv.DictReader(f)}

    traces_map: dict[str, dict[str, Any] | None] = {}
    for r in reqs:
        tf = traces_dir / f"{r['case_id']}.json"
        traces_map[r["case_id"]] = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else None

    print(f"Evaluating {len(reqs)} cases from {csv_path.name} (llm_judge={not args.no_llm_judge})...", flush=True)
    eval_results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        fut_map = {
            pool.submit(
                evaluate_case,
                req,
                pred_map[req["case_id"]],
                traces_map[req["case_id"]],
                usage_tracker=tracker,
                model=args.model,
                use_llm_judge=not args.no_llm_judge,
            ): req["case_id"]
            for req in reqs
            if req["case_id"] in pred_map
        }
        done = 0
        for fut in as_completed(fut_map):
            cid = fut_map[fut]
            done += 1
            res = fut.result()
            eval_results[cid] = res
            if done % 50 == 0 or done == len(fut_map) or res["overall_verdict"] != "PASS":
                print(f"[{done}/{len(fut_map)}] {cid}: {res['overall_verdict']} ({res['reason'][:90]})", flush=True)

    ordered = [eval_results[r["case_id"]] for r in reqs if r["case_id"] in eval_results]
    pass_cnt = sum(1 for r in ordered if r["overall_verdict"] == "PASS")
    warn_cnt = sum(1 for r in ordered if r["overall_verdict"] == "WARN")
    fail_cnt = sum(1 for r in ordered if r["overall_verdict"] == "FAIL")
    det_cnt = sum(1 for r in ordered if r["det_valid"])

    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Dataset**: `{req_path.name}` ({len(ordered)} cases evaluated)",
        f"- **Output CSV**: `{csv_path.name}`",
        f"- **Deterministic Verification Pass**: {det_cnt}/{len(ordered)} ({det_cnt/max(len(ordered),1)*100:.1f}%)",
        f"- **Overall Verdicts**: PASS={pass_cnt}, WARN={warn_cnt}, FAIL={fail_cnt}",
        "",
    ]

    if args.sample:
        cmp_stats = _compare_to_sample_ground_truth(pred_map, DATASET_DIR / "sample_output.csv")
        lines.extend(
            [
                "## Sample Ground-Truth Comparison",
                "",
                f"- **Exact Allocation Matches**: {cmp_stats['exact_alloc_matches']}/{cmp_stats['total_sample']}",
                f"- **Exact Unallocated Budget Matches**: {cmp_stats['exact_unalloc_matches']}/{cmp_stats['total_sample']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| Case ID | Campaign | Objective | Evidence | Reasoning | Decision | Overall | Tools Used | Reason |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for r in ordered:
        tools_str = ", ".join(dict.fromkeys(t.replace("tool_", "") for t in r["tools_called"])) or "n/a"
        reason_clean = str(r["reason"]).replace("\n", " ").replace("|", "/")
        lines.append(
            f"| `{r['case_id']}` | `{r['campaign_id']}` | {r['objective']} | "
            f"{r['evidence_status']} | {r['reasoning_status']} | {r['decision_status']} | "
            f"**{r['overall_verdict']}** | {tools_str} | {reason_clean} |"
        )

    eval_out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote evaluation report to {eval_out_path} (PASS={pass_cnt}, WARN={warn_cnt}, FAIL={fail_cnt})", flush=True)

    if not args.sample:
        # Merge the evaluator's own judge-call ledger into the full-run cost report
        # alongside the agent run's ledger, so usage_report.md reflects the true total cost.
        agent_ledger = TRACES_DIR / "usage_ledger.jsonl"
        agent_tracker = UsageTracker(ledger_path=agent_ledger)
        report_path = EVAL_DIR / "usage_report.md"
        agent_tracker.write_usage_report(
            report_path,
            num_requests=len(ordered),
            extra_ledger_paths=(ledger_path,),
        )
        print(f"Updated token & cost report (agent + evaluator) at {report_path}", flush=True)

    return 0 if fail_cnt == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
