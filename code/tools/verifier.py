"""Deterministic plan verification for schema, budget reconciliation, caps, metrics, and citations."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from config import DATASET_DIR
from tools.db_tools import get_ab_tests, get_case_performance, get_video_segments


def _valid_source_ids_for_case(
    case_id: str,
    campaign_id: str,
    as_of: str,
    perf: dict[str, Any],
    ab: dict[str, Any],
    vids: dict[str, Any],
) -> set[str]:
    valid: set[str] = {case_id, campaign_id}
    for s in perf.get("scopes", []):
        valid.add(s["scope_id"])
    for p in perf.get("performance_by_scope_ad", []):
        valid.add(p["ad_variant_id"])
        valid.add(p["scope_id"])
        if p.get("active_ad_limit"):
            valid.add(p["active_ad_limit"]["limit_id"])
        for h in p.get("prior_ad_limits_visible", []):
            valid.add(h["limit_id"])
        for f in p.get("future_effective_ad_limits", []):
            valid.add(f["limit_id"])
        for d in p.get("deliveries", []):
            valid.add(d["delivery_id"])
            for r in d.get("latest_outcomes", {}).values():
                valid.add(r["report_id"])
            for r in d.get("latest_secondary", {}).values():
                valid.add(r["report_id"])
    for comp in ab.get("ab_tests", []):
        valid.add(comp["comparison_id"])
        for arm in comp.get("arms", []):
            valid.add(arm["arm_id"])
            for did in arm.get("delivery_ids", []):
                valid.add(did)
            for rid in arm.get("outcome_report_ids", []):
                valid.add(rid)
            for rid in arm.get("secondary_report_ids", []):
                valid.add(rid)
            for ad_id in arm.get("ad_ids", []):
                valid.add(ad_id)
            for sc_id in arm.get("scope_ids", []):
                valid.add(sc_id)
    for seg in vids.get("video_segments", []):
        valid.add(seg["segment_report_id"])
        valid.add(seg["delivery_id"])
    with sqlite3.connect(str(DATASET_DIR / "ads.sqlite")) as conn_ads:
        for (aid,) in conn_ads.execute(
            "SELECT ad_id FROM ads WHERE campaign_id = ?", (campaign_id,)
        ).fetchall():
            valid.add(aid)
    with sqlite3.connect(str(DATASET_DIR / "delivery_report.sqlite")) as conn_del:
        for (did,) in conn_del.execute(
            "SELECT delivery_id FROM delivery_report WHERE delivery_date <= ?", (as_of,)
        ).fetchall():
            valid.add(did)
    return valid


def verify_plan(request_row: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any]:
    """Verify a candidate campaign plan dict against schema, DB ground truth, caps, and citations."""
    errors: list[str] = []
    warnings: list[str] = []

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

    required_keys = [
        "allocations_json",
        "unallocated_budget_usd",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
        "rationale",
    ]
    for k in required_keys:
        if k not in plan:
            errors.append(f"Missing top-level field `{k}`.")
    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings}

    # Check list types
    for list_k in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        val = plan[list_k]
        if not isinstance(val, list) or not all(isinstance(x, dict) for x in val):
            errors.append(f"`{list_k}` must be a JSON array of objects.")

    if not isinstance(plan.get("rationale"), str) or not plan["rationale"].strip():
        errors.append("`rationale` must be a non-empty string.")

    try:
        unalloc = float(plan["unallocated_budget_usd"])
    except (TypeError, ValueError):
        errors.append("`unallocated_budget_usd` must be numeric.")
        unalloc = -1.0

    if errors:
        return {"valid": False, "errors": errors, "warnings": warnings}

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

    scope_map = {s["scope_id"]: s for s in perf.get("scopes", [])}
    pair_map = {
        (p["ad_variant_id"], p["scope_id"]): p
        for p in perf.get("performance_by_scope_ad", [])
    }

    # 1. Allocations check
    allocs = plan["allocations_json"]
    total_alloc = 0.0
    scope_totals: dict[str, float] = {}
    seen_alloc_pairs: set[tuple[str, str]] = set()
    for i, a in enumerate(allocs):
        ad_id = a.get("ad_variant_id")
        sc_obj = a.get("scope")
        amt = a.get("allocation_usd")
        if not isinstance(ad_id, str) or not isinstance(sc_obj, dict) or not isinstance(sc_obj.get("scope_id"), str):
            errors.append(f"allocations_json[{i}] missing ad_variant_id or scope.scope_id.")
            continue
        sc_id = sc_obj["scope_id"]
        try:
            amt_f = float(amt)
        except (TypeError, ValueError):
            errors.append(f"allocations_json[{i}] allocation_usd is not numeric.")
            continue
        if amt_f <= 0:
            errors.append(f"allocations_json[{i}] allocation_usd ({amt_f}) must be > 0 (omit 0-spend rows).")
            continue
        if (ad_id, sc_id) in seen_alloc_pairs:
            errors.append(f"Duplicate allocation for ({ad_id}, {sc_id}). Merge into one entry.")
        seen_alloc_pairs.add((ad_id, sc_id))

        total_alloc += amt_f
        scope_totals[sc_id] = scope_totals.get(sc_id, 0.0) + amt_f

        if sc_id not in scope_map:
            errors.append(f"Allocated scope_id `{sc_id}` does not belong to {case_id}.")
            continue
        if scope_map[sc_id]["eligible"] != 1:
            errors.append(f"Allocated scope_id `{sc_id}` is ineligible (eligible=0).")

        pair = pair_map.get((ad_id, sc_id))
        if not pair or not pair.get("delivery_ids"):
            warnings.append(f"Allocated ({ad_id}, {sc_id}) has no historical delivery in this scope.")
        else:
            eff_cap = pair.get("effective_max_allocation_usd")
            if eff_cap is not None and amt_f > eff_cap + 1e-6:
                errors.append(
                    f"Allocation ${amt_f} for ({ad_id}, {sc_id}) exceeds effective cap ${eff_cap}."
                )
            sec = pair["secondary"]
            if sec["status"] != "confirmed" or sec["meets_limit"] is not True:
                errors.append(
                    f"Allocated ({ad_id}, {sc_id}) fails secondary check at cutoff: "
                    f"status={sec['status']}, value={sec['value']}, meets_limit={sec['meets_limit']}."
                )
            pri = pair["primary"]
            if pri["status"] != "confirmed":
                errors.append(
                    f"Allocated ({ad_id}, {sc_id}) has non-confirmed primary metric (status={pri['status']})."
                )
            # Check indivisible constraint hint in active ad_limit reason
            act_lim = pair.get("active_ad_limit")
            if act_lim and act_lim.get("reason"):
                rl = act_lim["reason"].lower()
                if ("indivisible" in rl or "no partial" in rl) and act_lim.get("max_spend_usd") is not None:
                    req_block = float(act_lim["max_spend_usd"])
                    if abs(amt_f - req_block) > 1e-6:
                        errors.append(
                            f"({ad_id}, {sc_id}) has an indivisible booking constraint requiring exactly ${req_block} (got ${amt_f})."
                        )

    for sc_id, sc_tot in scope_totals.items():
        sc = scope_map.get(sc_id)
        if sc and sc.get("max_spend_usd") is not None and sc_tot > float(sc["max_spend_usd"]) + 1e-6:
            errors.append(
                f"Total allocation ${sc_tot} in scope `{sc_id}` exceeds scope max_spend_usd ${sc['max_spend_usd']}."
            )

    if unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd ({unalloc}) cannot be negative.")
    if abs((total_alloc + unalloc) - budget_usd) > 1e-4:
        errors.append(
            f"Budget mismatch: allocations (${total_alloc}) + unallocated (${unalloc}) != budget (${budget_usd})."
        )

    # 2. decision_metrics_json check
    dms = plan["decision_metrics_json"]
    if not dms and pair_map:
        errors.append("decision_metrics_json must not be empty when candidate deliveries exist.")
    dm_pairs: set[tuple[str, str]] = set()
    for i, dm in enumerate(dms):
        ad_id = dm.get("ad_variant_id")
        sc_obj = dm.get("scope")
        if not isinstance(ad_id, str) or not isinstance(sc_obj, dict) or not isinstance(sc_obj.get("scope_id"), str):
            errors.append(f"decision_metrics_json[{i}] missing ad_variant_id or scope.scope_id.")
            continue
        sc_id = sc_obj["scope_id"]
        dm_pairs.add((ad_id, sc_id))
        pri = dm.get("primary")
        sec = dm.get("secondary")
        if not isinstance(pri, dict) or not isinstance(sec, dict):
            errors.append(f"decision_metrics_json[{i}] must have `primary` and `secondary` objects.")
            continue
        for k in ("name", "value", "unit", "status"):
            if k not in pri:
                errors.append(f"decision_metrics_json[{i}].primary missing `{k}`.")
        for k in ("name", "value", "unit", "status", "operator", "limit", "meets_limit"):
            if k not in sec:
                errors.append(f"decision_metrics_json[{i}].secondary missing `{k}`.")

        gt = pair_map.get((ad_id, sc_id))
        if gt and gt.get("delivery_ids"):
            gt_sec = gt["secondary"]
            if sec.get("status") != gt_sec["status"]:
                errors.append(
                    f"decision_metrics_json[{i}] ({ad_id}, {sc_id}) secondary.status={sec.get('status')} "
                    f"!= ground truth {gt_sec['status']}."
                )
            if gt_sec["value"] is not None and sec.get("value") is not None:
                if abs(float(sec["value"]) - float(gt_sec["value"])) > 0.05:
                    errors.append(
                        f"decision_metrics_json[{i}] ({ad_id}, {sc_id}) secondary.value={sec.get('value')} "
                        f"!= ground truth {gt_sec['value']}."
                    )
            if sec.get("meets_limit") != gt_sec["meets_limit"]:
                errors.append(
                    f"decision_metrics_json[{i}] ({ad_id}, {sc_id}) secondary.meets_limit={sec.get('meets_limit')} "
                    f"!= ground truth {gt_sec['meets_limit']}."
                )
            gt_pri = gt["primary"]
            if gt_pri["status"] in ("confirmed", "pending", "unavailable") and pri.get("status") not in (gt_pri["status"], "projected"):
                errors.append(
                    f"decision_metrics_json[{i}] ({ad_id}, {sc_id}) primary.status={pri.get('status')} "
                    f"!= ground truth {gt_pri['status']}."
                )
            if gt_pri["value"] is not None and pri.get("value") is not None and pri.get("status") == gt_pri["status"]:
                if abs(float(pri["value"]) - float(gt_pri["value"])) > 0.05:
                    errors.append(
                        f"decision_metrics_json[{i}] ({ad_id}, {sc_id}) primary.value={pri.get('value')} "
                        f"!= ground truth {gt_pri['value']}."
                    )

    for ad_id, sc_id in seen_alloc_pairs:
        if (ad_id, sc_id) not in dm_pairs:
            errors.append(f"Allocated ({ad_id}, {sc_id}) is missing from decision_metrics_json.")

    # 3. comparisons_json check
    for i, comp in enumerate(plan["comparisons_json"]):
        st = comp.get("status")
        if st not in ("analyzed", "proposed"):
            errors.append(f"comparisons_json[{i}].status must be 'analyzed' or 'proposed' (got {st!r}).")
        for req_c in ("arms", "varied", "held_fixed"):
            if not isinstance(comp.get(req_c), list) or not all(isinstance(x, str) for x in comp[req_c]):
                errors.append(f"comparisons_json[{i}].{req_c} must be a list of strings.")
        if st == "analyzed":
            if not comp.get("comparison_id"):
                errors.append(f"comparisons_json[{i}] status='analyzed' must include comparison_id.")
            if not comp.get("finding"):
                errors.append(f"comparisons_json[{i}] status='analyzed' must include finding.")
        elif st == "proposed":
            if comp.get("comparison_id") is not None:
                errors.append(f"comparisons_json[{i}] status='proposed' must have comparison_id: null.")
            if not comp.get("decision_rule"):
                errors.append(f"comparisons_json[{i}] status='proposed' must include decision_rule.")
            if comp.get("estimated_cost_usd") is not None and comp.get("available_for_test_usd") is not None:
                try:
                    avail = float(comp["available_for_test_usd"])
                    est = float(comp["estimated_cost_usd"])
                except (TypeError, ValueError):
                    errors.append(
                        f"comparisons_json[{i}] estimated_cost_usd/available_for_test_usd must be numeric."
                    )
                else:
                    if abs(avail - unalloc) > 1e-4:
                        errors.append(
                            f"comparisons_json[{i}].available_for_test_usd ({avail}) must equal unallocated_budget_usd ({unalloc})."
                        )
                    if "fits_budget" in comp:
                        expected_fits = est <= avail + 1e-6
                        if bool(comp["fits_budget"]) != expected_fits:
                            errors.append(
                                f"comparisons_json[{i}].fits_budget={comp['fits_budget']} contradicts "
                                f"estimated_cost_usd={est} vs available_for_test_usd={avail}."
                            )

    # 4. creative_recommendations_json check
    for i, cr in enumerate(plan["creative_recommendations_json"]):
        for req_cr in ("element", "proposed_change"):
            if not isinstance(cr.get(req_cr), str) or not cr[req_cr].strip():
                errors.append(f"creative_recommendations_json[{i}].{req_cr} must be a non-empty string.")
        if "ad_variant_id" not in cr:
            errors.append(f"creative_recommendations_json[{i}] must include `ad_variant_id` (string or null).")

    # 5. evidence_refs_json check
    refs = plan["evidence_refs_json"]
    if not refs:
        errors.append("evidence_refs_json must not be empty.")
    else:
        valid_ids = _valid_source_ids_for_case(case_id, campaign_id, as_of, perf, ab, vids)
        for i, ref in enumerate(refs):
            sid = ref.get("source_id")
            det = ref.get("detail")
            if not isinstance(sid, str) or not sid.strip() or not isinstance(det, str) or not det.strip():
                errors.append(f"evidence_refs_json[{i}] must have non-empty `source_id` and `detail`.")
            elif sid not in valid_ids:
                warnings.append(f"evidence_refs_json[{i}].source_id `{sid}` not in verified cutoff IDs for {case_id}.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }
