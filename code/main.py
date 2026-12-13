"""Entry point for running the HackerRank Orchestrate December 2026 campaign agent."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Ensure code/ is importable regardless of working directory.
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.campaign_agent import plan_to_csv_row, run_case  # noqa: E402
from config import AGENT_CONCURRENCY, AGENT_MODEL, DATASET_DIR, EVAL_DIR, REPO_ROOT, TRACES_DIR  # noqa: E402
from tools.media_inspector import prewarm_media_cache  # noqa: E402
from tools.usage_tracker import UsageTracker  # noqa: E402

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _load_requests(csv_path: Path) -> list[dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_output_csv(out_path: Path, rows: list[dict[str, Any]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the campaign budget & creative allocation agent.")
    parser.add_argument("--sample", action="store_true", help="Run against dataset/sample_marketing_requests.csv")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N requests")
    parser.add_argument("--case-id", nargs="*", default=None, help="Run specific case_id(s)")
    parser.add_argument("--concurrency", type=int, default=AGENT_CONCURRENCY, help="Parallel worker count")
    parser.add_argument("--model", type=str, default=AGENT_MODEL, help="Gemini model name")
    parser.add_argument("--output", type=str, default=None, help="Override output CSV path")
    parser.add_argument("--resume", action="store_true", help="Reuse existing valid traces in traces dir")
    parser.add_argument("--prewarm-only", action="store_true", help="Only populate Gemini VLM media cache")
    parser.add_argument("--skip-prewarm", action="store_true", help="Skip prewarming media cache upfront")
    args = parser.parse_args()

    ledger_path = TRACES_DIR / ("sample_usage_ledger.jsonl" if args.sample else "usage_ledger.jsonl")
    tracker = UsageTracker(ledger_path=ledger_path)
    if not args.resume and not args.case_id and not args.limit and not args.prewarm_only:
        tracker.reset()

    if not args.skip_prewarm:
        print("Prewarming Gemini VLM media cache (cached assets are skipped)...", flush=True)
        prewarm_stats = prewarm_media_cache(usage_tracker=tracker)
        print(f"Media cache status: {prewarm_stats}", flush=True)
        if args.prewarm_only:
            tracker.write_usage_report(
                EVAL_DIR / ("sample_usage_report.md" if args.sample else "usage_report.md"),
                num_requests=prewarm_stats["total_assets"],
            )
            return 0

    req_path = DATASET_DIR / ("sample_marketing_requests.csv" if args.sample else "marketing_requests.csv")
    out_path = Path(args.output) if args.output else (
        CODE_DIR / "sample_pred_output.csv" if args.sample else REPO_ROOT / "output.csv"
    )
    traces_dir = (CODE_DIR / "traces_sample") if args.sample else TRACES_DIR
    traces_dir.mkdir(parents=True, exist_ok=True)

    requests = _load_requests(req_path)
    if args.case_id:
        wanted = set(args.case_id)
        requests = [r for r in requests if r["case_id"] in wanted]
    if args.limit is not None:
        requests = requests[: args.limit]

    print(f"Running {len(requests)} requests from {req_path.name} with model={args.model}, concurrency={args.concurrency}", flush=True)

    results_by_case: dict[str, dict[str, Any]] = {}
    todo: list[dict[str, Any]] = []

    for req in requests:
        cid = req["case_id"]
        trace_file = traces_dir / f"{cid}.json"
        if args.resume and trace_file.exists():
            t = json.loads(trace_file.read_text(encoding="utf-8"))
            if t.get("final_plan") and (t.get("verification") or {}).get("valid"):
                results_by_case[cid] = {
                    "case_id": cid,
                    "plan": t["final_plan"],
                    "verification": t["verification"],
                }
                continue
        todo.append(req)

    if results_by_case:
        print(f"Resumed {len(results_by_case)} already-verified cases from traces.", flush=True)

    failures: list[str] = []
    done_count = len(results_by_case)
    total_count = len(requests)

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            fut_map = {
                pool.submit(
                    run_case,
                    req,
                    usage_tracker=tracker,
                    model=args.model,
                    save_trace=True,
                    traces_dir=traces_dir,
                ): req["case_id"]
                for req in todo
            }
            for fut in as_completed(fut_map):
                cid = fut_map[fut]
                done_count += 1
                try:
                    res = fut.result()
                    results_by_case[cid] = res
                    valid = (res.get("verification") or {}).get("valid")
                    status_tag = "OK" if valid else f"WARN({(res.get('verification') or {}).get('errors')})"
                    if res.get("plan") is None:
                        failures.append(cid)
                        status_tag = "FAILED(no plan)"
                    if done_count % 25 == 0 or done_count == total_count or status_tag != "OK":
                        print(f"[{done_count}/{total_count}] {cid}: {status_tag} ({res.get('latency_sec')}s)", flush=True)
                except Exception as exc:  # noqa: BLE001
                    failures.append(cid)
                    print(f"[{done_count}/{total_count}] {cid}: EXCEPTION {exc}", flush=True)

    if failures:
        print(f"ERROR: {len(failures)} cases failed to produce a plan: {failures[:10]}", file=sys.stderr)
        return 1

    ordered_csv_rows = [plan_to_csv_row(req["case_id"], results_by_case[req["case_id"]]["plan"]) for req in requests]
    _write_output_csv(out_path, ordered_csv_rows)
    print(f"Wrote {len(ordered_csv_rows)} rows to {out_path}", flush=True)

    report_path = EVAL_DIR / ("sample_usage_report.md" if args.sample else "usage_report.md")
    tracker.write_usage_report(
        report_path,
        num_requests=len(requests),
        include_phases=("media_inspection", "media_inspection_live", "campaign_agent"),
    )
    print(f"Wrote token & cost report to {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
