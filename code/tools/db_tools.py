"""Cutoff-aware SQLite and campaign brief retrieval tools."""

from __future__ import annotations

import math
import re
import sqlite3
from pathlib import Path
from typing import Any

from config import DATASET_DIR

_BRIEF_CACHE: dict[str, dict[str, str]] | None = None


def _connect(db_name: str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(DATASET_DIR / db_name))
    conn.row_factory = sqlite3.Row
    return conn


def _load_brief_index() -> dict[str, dict[str, str]]:
    global _BRIEF_CACHE
    if _BRIEF_CACHE is not None:
        return _BRIEF_CACHE
    index: dict[str, dict[str, str]] = {}
    brief_dir = DATASET_DIR / "campaign_briefs"
    for md_path in sorted(brief_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        m = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text)
        if m:
            cid = m.group(1).strip()
            index[cid] = {
                "campaign_id": cid,
                "filename": md_path.name,
                "content": text,
            }
    _BRIEF_CACHE = index
    return index


def get_campaign_brief(campaign_id: str) -> dict[str, Any]:
    """Retrieve the markdown brief for a campaign_id (goal, target audience, budget, deadline)."""
    idx = _load_brief_index()
    if campaign_id in idx:
        return idx[campaign_id]
    return {"error": f"No campaign brief found for {campaign_id}"}


def _format_ms(ms: int) -> str:
    """Format milliseconds as MM:SS or MM:SS.s (matching sample_output.csv style)."""
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec - mins * 60
    if abs(secs - round(secs)) < 1e-6:
        return f"{mins:02d}:{int(round(secs)):02d}"
    s_str = f"{secs:.3f}".rstrip("0").rstrip(".")
    if secs < 10:
        s_str = "0" + s_str
    return f"{mins:02d}:{s_str}"


def _eval_secondary(val: float | None, operator: str, limit_pct: float) -> bool | None:
    if val is None:
        return None
    if operator == "<=":
        return val <= limit_pct
    if operator == ">=":
        return val >= limit_pct
    if operator == "<":
        return val < limit_pct
    if operator == ">":
        return val > limit_pct
    return None


def _latest_outcome_rows(conn_out: sqlite3.Connection, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
    rows = conn_out.execute(
        """
        SELECT report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition
        FROM outcome_reports
        WHERE delivery_id = ? AND reported_on <= ?
        ORDER BY reported_on DESC, report_id DESC
        """,
        (delivery_id, as_of),
    ).fetchall()
    return [dict(r) for r in rows]


def _latest_secondary_rows(conn_sec: sqlite3.Connection, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
    rows = conn_sec.execute(
        """
        SELECT report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on
        FROM secondary_reports
        WHERE delivery_id = ? AND reported_on <= ?
        ORDER BY reported_on DESC, report_id DESC
        """,
        (delivery_id, as_of),
    ).fetchall()
    return [dict(r) for r in rows]


def get_case_performance(
    case_id: str,
    as_of: str,
    success_event: str,
    secondary_metric: str,
    objective: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    budget_usd: float,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Retrieve all scopes, deliveries, outcome/secondary reports, ad limits, and pooled metrics for a case at as_of."""
    with (
        _connect("case_scopes.sqlite") as conn_sc,
        _connect("delivery_report.sqlite") as conn_del,
        _connect("outcome_reports.sqlite") as conn_out,
        _connect("secondary_reports.sqlite") as conn_sec,
        _connect("ad_limits.sqlite") as conn_lim,
        _connect("ads.sqlite") as conn_ads,
    ):
        scopes = [
            dict(r)
            for r in conn_sc.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        ]
        if not scopes:
            return {"error": f"No scopes found for case_id={case_id}"}

        scope_ids = [s["scope_id"] for s in scopes]
        ph = ",".join("?" * len(scope_ids))

        deliveries = [
            dict(r)
            for r in conn_del.execute(
                f"""
                SELECT d.*, a.ad_source, a.brand, a.cta
                FROM delivery_report d
                LEFT JOIN ads a ON a.ad_id = d.ad_id
                WHERE d.scope_id IN ({ph}) AND d.delivery_date <= ?
                ORDER BY d.scope_id, d.ad_id, d.delivery_date, d.delivery_id
                """,
                (*scope_ids, as_of),
            ).fetchall()
        ] if False else []
        # ads.sqlite is a separate file, so query delivery_report and ads separately.
        deliveries = [
            dict(r)
            for r in conn_del.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({ph}) AND delivery_date <= ?
                ORDER BY scope_id, ad_id, delivery_date, delivery_id
                """,
                (*scope_ids, as_of),
            ).fetchall()
        ]
        ad_meta = {
            r["ad_id"]: dict(r)
            for r in conn_ads.execute("SELECT * FROM ads").fetchall()
        }

        all_limits = [
            dict(r)
            for r in conn_lim.execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({ph}) AND reported_on <= ?
                ORDER BY scope_id, ad_id, effective_on ASC, reported_on ASC, limit_id ASC
                """,
                (*scope_ids, as_of),
            ).fetchall()
        ]

        # Organize limits into active (effective_on <= as_of) vs future-effective (effective_on > as_of)
        limits_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
        for lim in all_limits:
            key = (lim["scope_id"], lim["ad_id"])
            bucket = limits_by_pair.setdefault(key, {"active": None, "history": [], "future_effective": []})
            if lim["effective_on"] <= as_of:
                bucket["history"].append(lim)
                bucket["active"] = lim  # ordered ascending, so last is most recent active
            else:
                bucket["future_effective"].append(lim)

        # Group deliveries by (scope_id, ad_id)
        del_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for d in deliveries:
            did = d["delivery_id"]
            out_rows = _latest_outcome_rows(conn_out, did, as_of)
            sec_rows = _latest_secondary_rows(conn_sec, did, as_of)

            # Latest per event/metric
            latest_out: dict[str, dict[str, Any]] = {}
            out_history: list[dict[str, Any]] = []
            for r in out_rows:
                out_history.append(r)
                if r["event"] not in latest_out:
                    latest_out[r["event"]] = r

            latest_sec: dict[str, dict[str, Any]] = {}
            sec_history: list[dict[str, Any]] = []
            for r in sec_rows:
                sec_history.append(r)
                if r["metric"] not in latest_sec:
                    latest_sec[r["metric"]] = r

            d["latest_outcomes_by_event"] = latest_out
            d["all_outcome_reports_visible"] = out_history
            d["latest_secondary_by_metric"] = latest_sec
            d["all_secondary_reports_visible"] = sec_history
            del_by_pair.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

        scope_map = {s["scope_id"]: s for s in scopes}
        pair_summaries: list[dict[str, Any]] = []

        for (sc_id, ad_id), dels in sorted(del_by_pair.items()):
            sc = scope_map[sc_id]
            tot_spend = round(sum(float(d["spend_usd"]) for d in dels), 2)
            tot_imp = sum(int(d["impressions"]) for d in dels)
            tot_clicks = sum(int(d["clicks"]) for d in dels)

            # Pool primary outcome
            target_out_reports = [d["latest_outcomes_by_event"].get(success_event) for d in dels]
            if any(r is None for r in target_out_reports):
                p_status = "unavailable"
                q_outcomes = None
                p_settles = [r["settles_on"] for r in target_out_reports if r and r.get("settles_on")]
            elif any(r["count"] is None for r in target_out_reports):
                p_status = "pending"
                q_outcomes = None
                p_settles = [r["settles_on"] for r in target_out_reports if r and r.get("settles_on")]
            else:
                q_outcomes = sum(int(r["count"]) for r in target_out_reports)
                p_status = "confirmed"
                p_settles = []

            # Compute primary value
            primary_val: float | int | None = None
            primary_unit = "USD"
            if objective == "cost_per_outcome":
                primary_unit = "USD"
                if p_status == "confirmed":
                    if q_outcomes and q_outcomes > 0:
                        primary_val = round(tot_spend / q_outcomes, 2)
                    else:
                        p_status = "unavailable"
                        primary_val = None
            elif objective == "max_confirmed_outcomes":
                primary_unit = "count"
                if p_status == "confirmed":
                    primary_val = q_outcomes
            elif objective == "net_value":
                primary_unit = "USD"
                if p_status == "confirmed" and outcome_value_usd is not None:
                    ic = incentive_cost_usd or 0.0
                    primary_val = round(q_outcomes * (outcome_value_usd - ic) - tot_spend, 2)

            # Pool secondary metric
            target_sec_reports = [d["latest_secondary_by_metric"].get(secondary_metric) for d in dels]
            sec_num = None
            sec_den = None
            sec_val = None
            sec_settles: list[str] = []
            if any(r is None for r in target_sec_reports):
                sec_status = "unavailable"
            elif any(r["numerator"] is None for r in target_sec_reports):
                sec_status = "pending"
                sec_settles = [r["settles_on"] for r in target_sec_reports if r and r.get("settles_on")]
            else:
                sec_num = sum(int(r["numerator"]) for r in target_sec_reports)
                sec_den = sum(int(r["denominator"]) for r in target_sec_reports)
                if sec_den == 0:
                    sec_status = "unavailable"
                else:
                    sec_status = "confirmed"
                    sec_val = round((sec_num / sec_den) * 100.0, 2)

            meets = _eval_secondary(sec_val, secondary_operator, secondary_limit_pct)

            # Max tolerable bad count if operator is <=
            max_tolerable_numerator = None
            if sec_den is not None and secondary_operator == "<=":
                max_tolerable_numerator = math.floor(sec_den * secondary_limit_pct / 100.0 + 1e-9)

            lim_info = limits_by_pair.get((sc_id, ad_id), {"active": None, "history": [], "future_effective": []})
            active_lim = lim_info["active"]
            scope_cap = sc["max_spend_usd"]
            ad_cap = active_lim["max_spend_usd"] if active_lim else None

            caps = [c for c in (budget_usd, scope_cap, ad_cap) if c is not None]
            eff_max = min(caps) if caps else budget_usd
            if sc["eligible"] == 0:
                eff_max = 0.0

            meta = ad_meta.get(ad_id, {})
            pair_summaries.append(
                {
                    "scope_id": sc_id,
                    "ad_variant_id": ad_id,
                    "ad_source": meta.get("ad_source"),
                    "brand": meta.get("brand"),
                    "eligible": bool(sc["eligible"]),
                    "scope_max_spend_usd": scope_cap,
                    "active_ad_limit": active_lim,
                    "prior_ad_limits_visible": lim_info["history"][:-1] if len(lim_info["history"]) > 1 else [],
                    "future_effective_ad_limits": lim_info["future_effective"],
                    "effective_max_allocation_usd": eff_max,
                    "delivery_ids": [d["delivery_id"] for d in dels],
                    "pooled_spend_usd": tot_spend,
                    "pooled_impressions": tot_imp,
                    "pooled_clicks": tot_clicks,
                    "qualifying_outcomes": q_outcomes,
                    "outcomes_per_dollar": round(q_outcomes / tot_spend, 6) if (q_outcomes is not None and tot_spend > 0) else None,
                    "primary": {
                        "name": objective,
                        "value": primary_val,
                        "unit": primary_unit,
                        "status": p_status,
                        "settles_on": p_settles,
                    },
                    "secondary": {
                        "name": secondary_metric,
                        "value": sec_val,
                        "numerator": sec_num,
                        "denominator": sec_den,
                        "max_tolerable_numerator_at_limit": max_tolerable_numerator,
                        "unit": "percent",
                        "status": sec_status,
                        "operator": secondary_operator,
                        "limit": secondary_limit_pct,
                        "meets_limit": meets,
                        "settles_on": sec_settles,
                    },
                    "deliveries": [
                        {
                            "delivery_id": d["delivery_id"],
                            "delivery_date": d["delivery_date"],
                            "spend_usd": d["spend_usd"],
                            "impressions": d["impressions"],
                            "clicks": d["clicks"],
                            "interactions": d["interactions"],
                            "video_starts": d["video_starts"],
                            "latest_outcomes": d["latest_outcomes_by_event"],
                            "latest_secondary": d["latest_secondary_by_metric"],
                        }
                        for d in dels
                    ],
                }
            )

        # Also check if any ad_limits exist for an ad in a scope WITHOUT deliveries
        for (sc_id, ad_id), lim_info in sorted(limits_by_pair.items()):
            if (sc_id, ad_id) not in del_by_pair:
                pair_summaries.append(
                    {
                        "scope_id": sc_id,
                        "ad_variant_id": ad_id,
                        "eligible": bool(scope_map[sc_id]["eligible"]),
                        "scope_max_spend_usd": scope_map[sc_id]["max_spend_usd"],
                        "active_ad_limit": lim_info["active"],
                        "future_effective_ad_limits": lim_info["future_effective"],
                        "delivery_ids": [],
                        "note": "Ad limit exists without delivery records in this scope.",
                    }
                )

        return {
            "case_id": case_id,
            "as_of": as_of,
            "scopes": scopes,
            "performance_by_scope_ad": pair_summaries,
        }


def get_ab_tests(
    case_id: str,
    campaign_id: str,
    as_of: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    objective: str,
) -> dict[str, Any]:
    """Retrieve completed/visible A/B comparisons (reported_on <= as_of) relevant to the case or campaign."""
    with (
        _connect("case_scopes.sqlite") as conn_sc,
        _connect("delivery_report.sqlite") as conn_del,
        _connect("outcome_reports.sqlite") as conn_out,
        _connect("secondary_reports.sqlite") as conn_sec,
        _connect("ab_tests.sqlite") as conn_ab,
        _connect("ads.sqlite") as conn_ads,
    ):
        case_scopes = {
            r["scope_id"]: dict(r)
            for r in conn_sc.execute("SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()
        }
        campaign_ads = {
            r["ad_id"]
            for r in conn_ads.execute("SELECT ad_id FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()
        }

        all_ab = [
            dict(r)
            for r in conn_ab.execute(
                "SELECT * FROM ab_tests WHERE reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                (as_of,),
            ).fetchall()
        ]

        # Group by comparison_id
        by_comp: dict[str, list[dict[str, Any]]] = {}
        for row in all_ab:
            by_comp.setdefault(row["comparison_id"], []).append(row)

        relevant: list[dict[str, Any]] = []
        for comp_id, rows in sorted(by_comp.items()):
            dids = [r["delivery_id"] for r in rows]
            ph = ",".join("?" * len(dids))
            del_map = {
                d["delivery_id"]: dict(d)
                for d in conn_del.execute(
                    f"SELECT * FROM delivery_report WHERE delivery_id IN ({ph}) AND delivery_date <= ?",
                    (*dids, as_of),
                ).fetchall()
            }
            # Relevant if any delivery is in case_scopes OR any delivery's ad_id belongs to campaign_id
            in_case = any(del_map[d]["scope_id"] in case_scopes for d in del_map)
            in_campaign = any(del_map[d]["ad_id"] in campaign_ads for d in del_map)
            if not (in_case or in_campaign):
                continue

            arms_grouped: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                arms_grouped.setdefault(r["arm_id"], []).append(r)

            arms_out: list[dict[str, Any]] = []
            for arm_id, arm_rows in sorted(arms_grouped.items()):
                arm_dids = [ar["delivery_id"] for ar in arm_rows if ar["delivery_id"] in del_map]
                arm_dels = [del_map[did] for did in arm_dids]
                tot_spend = round(sum(float(d["spend_usd"]) for d in arm_dels), 2)
                ad_ids = sorted({d["ad_id"] for d in arm_dels})
                sc_ids = sorted({d["scope_id"] for d in arm_dels})

                # Pool outcomes and secondary across arm deliveries
                out_reports = []
                sec_reports = []
                for did in arm_dids:
                    o_list = [r for r in _latest_outcome_rows(conn_out, did, as_of) if r["event"] == success_event]
                    out_reports.append(o_list[0] if o_list else None)
                    s_list = [r for r in _latest_secondary_rows(conn_sec, did, as_of) if r["metric"] == secondary_metric]
                    sec_reports.append(s_list[0] if s_list else None)

                if arm_dels and all(r is not None and r["count"] is not None for r in out_reports):
                    q_out = sum(int(r["count"]) for r in out_reports)
                    o_status = "confirmed"
                    cpo = round(tot_spend / q_out, 2) if q_out > 0 else None
                elif any(r is not None and r["count"] is None for r in out_reports):
                    q_out = None
                    o_status = "pending"
                    cpo = None
                else:
                    q_out = None
                    o_status = "unavailable"
                    cpo = None

                if arm_dels and all(r is not None and r["numerator"] is not None and r["denominator"] > 0 for r in sec_reports):
                    s_num = sum(int(r["numerator"]) for r in sec_reports)
                    s_den = sum(int(r["denominator"]) for r in sec_reports)
                    s_val = round((s_num / s_den) * 100.0, 2)
                    s_status = "confirmed"
                    meets = _eval_secondary(s_val, secondary_operator, secondary_limit_pct)
                elif any(r is not None and r["numerator"] is None for r in sec_reports):
                    s_num = s_den = s_val = None
                    s_status = "pending"
                    meets = None
                else:
                    s_num = s_den = s_val = None
                    s_status = "unavailable"
                    meets = None

                arms_out.append(
                    {
                        "arm_id": arm_id,
                        "ad_ids": ad_ids,
                        "scope_ids": sc_ids,
                        "delivery_ids": arm_dids,
                        "in_current_case_scopes": all(s in case_scopes for s in sc_ids),
                        "assignment_method": arm_rows[0]["assignment_method"],
                        "changed_element": arm_rows[0]["changed_element"],
                        "held_fixed": arm_rows[0]["held_fixed"],
                        "reported_on": arm_rows[0]["reported_on"],
                        "pooled_spend_usd": tot_spend,
                        "qualifying_outcomes": q_out,
                        "cost_per_outcome_usd": cpo,
                        "outcome_status": o_status,
                        "outcome_report_ids": [r["report_id"] for r in out_reports if r],
                        "secondary_rate_pct": s_val,
                        "secondary_numerator": s_num,
                        "secondary_denominator": s_den,
                        "secondary_status": s_status,
                        "meets_secondary_limit": meets,
                        "secondary_report_ids": [r["report_id"] for r in sec_reports if r],
                    }
                )

            relevant.append(
                {
                    "comparison_id": comp_id,
                    "matches_current_case_scopes": in_case,
                    "arms": arms_out,
                }
            )

        return {"case_id": case_id, "as_of": as_of, "ab_tests": relevant}


def get_video_segments(case_id: str, as_of: str) -> dict[str, Any]:
    """Retrieve timestamped video segment engagement metrics (reported_on <= as_of) for deliveries in this case."""
    with (
        _connect("case_scopes.sqlite") as conn_sc,
        _connect("delivery_report.sqlite") as conn_del,
        _connect("video_segment_metrics.sqlite") as conn_vid,
    ):
        scopes = [
            r["scope_id"]
            for r in conn_sc.execute("SELECT scope_id FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()
        ]
        if not scopes:
            return {"case_id": case_id, "segments": []}
        ph = ",".join("?" * len(scopes))
        dels = [
            dict(r)
            for r in conn_del.execute(
                f"SELECT delivery_id, scope_id, ad_id, delivery_date FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                (*scopes, as_of),
            ).fetchall()
        ]
        if not dels:
            return {"case_id": case_id, "segments": []}
        del_map = {d["delivery_id"]: d for d in dels}
        dids = list(del_map.keys())
        ph2 = ",".join("?" * len(dids))
        segs = [
            dict(r)
            for r in conn_vid.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({ph2}) AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms, segment_end_ms
                """,
                (*dids, as_of),
            ).fetchall()
        ]
        for s in segs:
            d = del_map[s["delivery_id"]]
            s["scope_id"] = d["scope_id"]
            s["ad_id"] = d["ad_id"]
            s["timestamp_range"] = f"{_format_ms(s['segment_start_ms'])}–{_format_ms(s['segment_end_ms'])}"
            starts = s["playbacks_at_start"] or 0
            s["retention_pct"] = round((s["playbacks_at_end"] / starts) * 100.0, 2) if starts > 0 else None
            if s["cta_clicks"] is not None and starts > 0:
                s["cta_clicks_per_100_playbacks"] = round((s["cta_clicks"] / starts) * 100.0, 2)
            else:
                s["cta_clicks_per_100_playbacks"] = None
        return {"case_id": case_id, "as_of": as_of, "video_segments": segs}


def lookup_delivery_extract(delivery_id: str, as_of: str) -> dict[str, Any]:
    """Inspect a specific delivery_id (including ineligible or peer deliveries) with all reports <= as_of."""
    with (
        _connect("delivery_report.sqlite") as conn_del,
        _connect("case_scopes.sqlite") as conn_sc,
        _connect("outcome_reports.sqlite") as conn_out,
        _connect("secondary_reports.sqlite") as conn_sec,
        _connect("ads.sqlite") as conn_ads,
        _connect("video_segment_metrics.sqlite") as conn_vid,
    ):
        d = conn_del.execute("SELECT * FROM delivery_report WHERE delivery_id = ?", (delivery_id,)).fetchone()
        if not d:
            return {"error": f"Delivery {delivery_id} not found"}
        d_dict = dict(d)
        if d_dict["delivery_date"] > as_of:
            return {"error": f"Delivery {delivery_id} occurred on {d_dict['delivery_date']} after cutoff {as_of}"}
        sc = conn_sc.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (d_dict["scope_id"],)).fetchone()
        ad = conn_ads.execute("SELECT * FROM ads WHERE ad_id = ?", (d_dict["ad_id"],)).fetchone()
        outs = _latest_outcome_rows(conn_out, delivery_id, as_of)
        secs = _latest_secondary_rows(conn_sec, delivery_id, as_of)
        vids = [
            dict(r)
            for r in conn_vid.execute(
                "SELECT * FROM video_segment_metrics WHERE delivery_id = ? AND reported_on <= ?",
                (delivery_id, as_of),
            ).fetchall()
        ]
        return {
            "delivery": d_dict,
            "scope": dict(sc) if sc else None,
            "ad": dict(ad) if ad else None,
            "outcome_reports_visible": outs,
            "secondary_reports_visible": secs,
            "video_segment_metrics_visible": vids,
        }


def get_campaign_ads_metadata(campaign_id: str, include_peers: bool = True) -> list[dict[str, Any]]:
    """Retrieve ad catalog rows (copy, CTA, media_path, ad_source, brand) for a campaign."""
    with _connect("ads.sqlite") as conn_ads:
        if include_peers:
            rows = conn_ads.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_source, ad_id",
                (campaign_id,),
            ).fetchall()
        else:
            rows = conn_ads.execute(
                "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign' ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
        return [dict(r) for r in rows]


def project_net_value(
    reservation_spend_usd: float,
    historical_qualifying_outcomes: int,
    historical_spend_usd: float,
    gross_contribution_per_outcome_usd: float,
    incentive_cost_per_outcome_usd: float = 0.0,
    floor_outcomes: bool = True,
) -> dict[str, Any]:
    """Deterministic helper to project whole qualifying outcomes and net contribution for a reservation block."""
    if historical_spend_usd <= 0:
        return {"error": "historical_spend_usd must be > 0"}
    rate = historical_qualifying_outcomes / historical_spend_usd
    raw_proj = reservation_spend_usd * rate
    proj_outcomes = math.floor(raw_proj + 1e-9) if floor_outcomes else round(raw_proj, 4)
    net_per_outcome = gross_contribution_per_outcome_usd - incentive_cost_per_outcome_usd
    gross_total = round(proj_outcomes * gross_contribution_per_outcome_usd, 2)
    incentive_total = round(proj_outcomes * incentive_cost_per_outcome_usd, 2)
    net_contrib_before_media = round(proj_outcomes * net_per_outcome, 2)
    net_value_after_media = round(net_contrib_before_media - reservation_spend_usd, 2)
    return {
        "reservation_spend_usd": reservation_spend_usd,
        "historical_outcomes_per_dollar": round(rate, 6),
        "raw_projected_outcomes": round(raw_proj, 4),
        "projected_whole_outcomes": proj_outcomes,
        "net_contribution_per_outcome_usd": round(net_per_outcome, 4),
        "total_contribution_before_media_usd": net_contrib_before_media,
        "net_value_after_media_usd": net_value_after_media,
        "is_positive_net_value": net_value_after_media > 0,
    }
