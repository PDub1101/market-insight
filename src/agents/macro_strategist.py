"""
Stage 1B Agent: Macro & Exposure Strategist
Reads market indices (VIX, Gold, SPY, QQQ, Russell 2K), the 3-tier quantitative
regime, and current portfolio sector weights to recommend target_invested_pct
and bucket_tilt (which Python deterministically clamps inside regime bounds).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List
from typing_extensions import TypedDict

from src.agents.client import call_gemini_json

VALID_TILTS = {"CORE", "SWING", "DEFENSIVE", "BALANCED"}


class MacroSchema(TypedDict):
    regime_assessment: str
    target_invested_pct: float
    bucket_tilt: str
    sector_caution: List[str]
    summary: str


def _deterministic_fallback(regime: Dict[str, Any], sector_weights: Dict[str, float]) -> Dict[str, Any]:
    tier = regime["tier"]
    target_inv = round(1.0 - float(regime["base_cash_pct"]), 2)
    tilt = "CORE" if tier == "UPTREND" else ("DEFENSIVE" if tier == "DEFENSIVE" else "BALANCED")
    caution = [sec for sec, w in sector_weights.items() if w >= 0.24]
    return {
        "regime_assessment": tier,
        "target_invested_pct": target_inv,
        "bucket_tilt": tilt,
        "sector_caution": caution,
        "summary": (
            f"Deterministic macro baseline: regime={tier} "
            f"(SPY ${regime['spy_price']:.2f} vs 20d ${regime['spy_sma20']:.2f} / 50d ${regime['spy_sma50']:.2f}), "
            f"targeting {target_inv*100:.0f}% invested with {tilt} tilt."
        ),
    }


def run_macro_strategist(
    day_date: str,
    market_ribbon: List[Dict[str, Any]],
    regime: Dict[str, Any],
    portfolio_overview: Dict[str, Any],
) -> Dict[str, Any]:
    ribbon_brief = [
        {"label": r.get("label"), "price": r.get("price"), "day_pct": r.get("pct")}
        for r in (market_ribbon or [])
    ]
    prompt = (
        f"You are the Macro & Exposure Strategist for a $7,000 US equity portfolio on {day_date}.\n"
        f"Market snapshot: {json.dumps(ribbon_brief)}\n"
        f"Quantitative 3-tier regime: {json.dumps(regime)}\n"
        f"Current portfolio: equity=${portfolio_overview.get('total_equity')}, "
        f"cash_pct={portfolio_overview.get('cash_pct')}%, "
        f"sector_weights={json.dumps(portfolio_overview.get('sector_weights', {}))}\n\n"
        f"Recommend target_invested_pct inside [{regime['invested_min']}, {regime['invested_max']}] "
        "(Python will clamp strictly to this range).\n"
        "bucket_tilt MUST be one of: CORE, SWING, DEFENSIVE, BALANCED.\n"
        "Return strict JSON matching the schema."
    )

    parsed, meta = call_gemini_json(
        prompt,
        max_output_tokens=360,
        temperature=0.1,
        role="macro_strategist",
        response_schema=MacroSchema,
    )

    if parsed:
        raw_tilt = str(parsed.get("bucket_tilt", "BALANCED")).upper().strip()
        tilt = raw_tilt if raw_tilt in VALID_TILTS else "BALANCED"
        try:
            raw_inv = float(parsed.get("target_invested_pct", 1.0 - regime["base_cash_pct"]))
        except Exception:
            raw_inv = 1.0 - float(regime["base_cash_pct"])
        out = {
            "regime_assessment": str(parsed.get("regime_assessment", regime["tier"])).upper().strip(),
            "target_invested_pct": round(raw_inv, 3),
            "bucket_tilt": tilt,
            "sector_caution": [str(x)[:60] for x in (parsed.get("sector_caution") or [])[:4]],
            "summary": str(parsed.get("summary", ""))[:320],
        }
    else:
        out = _deterministic_fallback(regime, portfolio_overview.get("sector_weights", {}))

    out["model_used"] = meta["model_used"]
    out["latency_ms"] = meta["latency_ms"]
    return out
