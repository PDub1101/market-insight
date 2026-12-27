"""
Stage 3 Agent: Weekly Attribution & Memory Post-Mortem (Fridays After Close Only)
Grades matured counterfactual vetoes and realized closed v3 trades, then distills
at most 1–2 concrete evidence-backed rules into model_memory_v3.json.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

from src.agents.client import call_gemini_json


class WeeklyRuleItem(TypedDict):
    rule_id: str
    condition: str
    action_hint: str
    evidence_summary: str


class WeeklyPostmortemSchema(TypedDict):
    weekly_summary: str
    new_rules: List[WeeklyRuleItem]


def should_run_weekly_postmortem(day_date: str, memory_v3: Dict[str, Any]) -> bool:
    d_obj = dt.datetime.strptime(day_date, "%Y-%m-%d")
    if d_obj.weekday() != 4:  # Friday only
        return False
    iso_week = f"{d_obj.isocalendar().year}-W{d_obj.isocalendar().week:02d}"
    existing_weeks = {pm.get("iso_week") for pm in (memory_v3.get("weekly_postmortems") or [])}
    return iso_week not in existing_weeks


def run_weekly_postmortem(
    day_date: str,
    memory_v3: Dict[str, Any],
    closed_trades_v3: List[Dict[str, Any]],
    veto_ledger_v3: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not should_run_weekly_postmortem(day_date, memory_v3):
        return None

    d_obj = dt.datetime.strptime(day_date, "%Y-%m-%d")
    iso_week = f"{d_obj.isocalendar().year}-W{d_obj.isocalendar().week:02d}"

    week_closed = [c for c in closed_trades_v3 if c.get("date", "") >= (d_obj - dt.timedelta(days=6)).strftime("%Y-%m-%d")]
    graded_vetoes = [v for v in veto_ledger_v3 if v.get("graded", False)]
    cum_veto_alpha = round(sum(float(v.get("veto_alpha_dollars", 0.0) or 0.0) for v in graded_vetoes), 2)
    closed_pnl = round(sum(float(c.get("realized_pnl_dollars", 0.0) or 0.0) for c in week_closed), 2)

    prompt = (
        f"You are the Weekly Portfolio Post-Mortem Analyst for Market Insight v3.0 ({iso_week}, ending {day_date}).\n"
        f"Closed trades this week ({len(week_closed)}, realized PnL ${closed_pnl:+.2f}): "
        f"{json.dumps(week_closed[-12:])}\n"
        f"Graded counterfactual vetoes ({len(graded_vetoes)}, cumulative veto alpha ${cum_veto_alpha:+.2f}): "
        f"{json.dumps(graded_vetoes[-12:])}\n"
        f"Existing rules: {json.dumps((memory_v3.get('learned_rules') or [])[-8:])}\n\n"
        "Generate a concise evidence-based weekly summary and AT MOST 1-2 concrete new rules "
        "(use RULE-STOCK-### IDs). Only add a rule if the data actually supports it."
    )

    parsed, meta = call_gemini_json(
        prompt,
        max_output_tokens=480,
        temperature=0.15,
        role="weekly_postmortem",
        response_schema=WeeklyPostmortemSchema,
    )

    if parsed:
        summary = str(parsed.get("weekly_summary", ""))[:500]
        new_rules = (parsed.get("new_rules") or [])[:2]
    else:
        summary = (
            f"Week {iso_week}: {len(week_closed)} closed v3 trade(s) (${closed_pnl:+.2f} realized), "
            f"{len(graded_vetoes)} graded veto(s) (${cum_veto_alpha:+.2f} cumulative veto alpha)."
        )
        new_rules = []

    record = {
        "iso_week": iso_week,
        "date": day_date,
        "closed_count": len(week_closed),
        "realized_pnl_dollars": closed_pnl,
        "graded_vetoes_count": len(graded_vetoes),
        "cumulative_veto_alpha_dollars": cum_veto_alpha,
        "summary": summary,
        "model_used": meta["model_used"],
        "rules_added": len(new_rules),
    }

    memory_v3.setdefault("weekly_postmortems", []).append(record)
    for r in new_rules:
        if isinstance(r, dict) and r.get("rule_id") and r.get("condition"):
            memory_v3.setdefault("learned_rules", []).append({
                "date": day_date,
                "iso_week": iso_week,
                "rule_id": str(r["rule_id"])[:32],
                "condition": str(r["condition"])[:240],
                "action_hint": str(r.get("action_hint", ""))[:180],
                "evidence_summary": str(r.get("evidence_summary", ""))[:240],
            })
    return record
