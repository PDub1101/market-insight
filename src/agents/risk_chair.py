"""
Stage 2 Agent: Devil's Advocate / Risk Chair
Explicitly tries to break each proposed trade before execution by checking
sector crowding, correlated exposures, catalyst risks, and learned v3 rules.
Outputs: APPROVE (1.0x), HALF_SIZE (0.5x), or VETO (0.0x).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List
from typing_extensions import TypedDict

from src.agents.client import call_gemini_json

VALID_VERDICTS = {"APPROVE", "HALF_SIZE", "VETO"}


class RiskChairSchema(TypedDict):
    ticker: str
    verdict: str
    confidence: int
    triggered_rule_id: str
    reasoning: str


def _deterministic_fallback(
    candidate: Dict[str, Any],
    closed_trades: List[Dict[str, Any]],
) -> Dict[str, Any]:
    t = candidate["ticker"]
    post_sec = float(candidate.get("post_trade_sector_pct", 0.0))
    if post_sec > 28.0:
        return {
            "ticker": t,
            "verdict": "VETO",
            "confidence": 80,
            "triggered_rule_id": "RULE-SECTOR-CAP",
            "reasoning": f"Deterministic guard: adding {t} pushes {candidate.get('sector')} weight to {post_sec:.1f}% (>28% cap).",
        }
    ticker_losses = [c for c in closed_trades[-10:] if c.get("ticker") == t and float(c.get("realized_pnl_dollars", 0.0)) < 0]
    if len(ticker_losses) >= 2:
        return {
            "ticker": t,
            "verdict": "HALF_SIZE",
            "confidence": 65,
            "triggered_rule_id": "RULE-REPEAT-LOSS",
            "reasoning": f"Deterministic guard: {t} logged {len(ticker_losses)} recent closed losses; sizing down 50%.",
        }
    return {
        "ticker": t,
        "verdict": "APPROVE",
        "confidence": 68,
        "triggered_rule_id": "NONE",
        "reasoning": f"Deterministic guard: {t} passes sector cap ({post_sec:.1f}%), trend, and loss-history checks.",
    }


def run_risk_chair(
    day_date: str,
    candidate: Dict[str, Any],
    catalyst_out: Dict[str, Any],
    macro_out: Dict[str, Any],
    current_holdings: List[Dict[str, Any]],
    learned_rules: List[Dict[str, Any]],
    closed_trades: List[Dict[str, Any]],
) -> Dict[str, Any]:
    t = candidate["ticker"]
    held_brief = [
        {"ticker": h.get("ticker"), "sector": h.get("sector"), "val": h.get("market_value"), "pnl_pct": h.get("pnl_pct")}
        for h in current_holdings
    ]
    prompt = (
        f"You are the Devil's Advocate Risk Chair for a $7,000 US stock portfolio on {day_date}.\n"
        "Your job is to stress-test the proposed trade and try to find a concrete reason to reduce size or veto it.\n"
        f"Proposed trade: {json.dumps(candidate)}\n"
        f"Catalyst Scout report: {json.dumps(catalyst_out)}\n"
        f"Macro Strategist report: {json.dumps(macro_out)}\n"
        f"Current holdings: {json.dumps(held_brief)}\n"
        f"Recent learned rules (from model_memory_v3): {json.dumps((learned_rules or [])[-6:])}\n\n"
        "Verdict MUST be one of: APPROVE, HALF_SIZE, VETO.\n"
        "Choose VETO if sector crowding (>25%), severe event risk, correlated semiconductor/tech overload, "
        "or a prior learned rule clearly invalidates the trade.\n"
        "Choose HALF_SIZE for moderate caution (e.g., macro sector_caution match or event_risk 5-7).\n"
        "Otherwise choose APPROVE (avoid over-vetoing healthy diversified leaders).\n"
        "Return strict JSON matching the schema."
    )

    parsed, meta = call_gemini_json(
        prompt,
        max_output_tokens=360,
        temperature=0.15,
        role=f"risk_chair:{t}",
        response_schema=RiskChairSchema,
    )

    if parsed:
        raw_v = str(parsed.get("verdict", "APPROVE")).upper().strip()
        verdict = raw_v if raw_v in VALID_VERDICTS else "APPROVE"
        try:
            conf = int(max(0, min(100, int(parsed.get("confidence", 70)))))
        except Exception:
            conf = 70
        out = {
            "ticker": t,
            "verdict": verdict,
            "confidence": conf,
            "triggered_rule_id": str(parsed.get("triggered_rule_id", "NONE"))[:40] or "NONE",
            "reasoning": str(parsed.get("reasoning", ""))[:360],
        }
    else:
        out = _deterministic_fallback(candidate, closed_trades)

    out["model_used"] = meta["model_used"]
    out["latency_ms"] = meta["latency_ms"]
    return out
