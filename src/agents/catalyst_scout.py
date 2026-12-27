"""
Stage 1A Agent: Catalyst & Event Scout
Evaluates live Yahoo Finance news headlines and earnings proximity for a single
Stage-0 candidate ticker. Outputs strictly typed event-risk telemetry.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List
from typing_extensions import TypedDict

from src.agents.client import call_gemini_json


class CatalystSchema(TypedDict):
    ticker: str
    event_risk_0_10: int
    earnings_imminent: bool
    catalyst_bias: float
    red_flags: List[str]
    summary: str


def _deterministic_fallback(candidate: Dict[str, Any], headlines: List[Dict[str, str]]) -> Dict[str, Any]:
    text_blob = " ".join(h.get("title", "") for h in headlines).lower()
    red_flags: List[str] = []
    risk = 2
    earnings = False
    if any(k in text_blob for k in ("earnings", "guidance", "quarterly results", "reports q")):
        earnings = True
        risk = max(risk, 5)
        red_flags.append("Headline mentions earnings/guidance")
    if any(k in text_blob for k in ("lawsuit", "sec ", "subpoena", "recall", "downgrade", "cuts forecast", "miss", "investigation")):
        risk = max(risk, 7)
        red_flags.append("Negative risk keyword detected in headlines")
    bias = 0.2 if float(candidate.get("ret_5d", 0.0)) > 0 else -0.1
    summary = (
        f"Fallback headline check for {candidate['ticker']}: scanned {len(headlines)} headline(s), "
        f"event_risk={risk}/10" + (f" ({'; '.join(red_flags)})." if red_flags else " with no acute red flags.")
    )
    return {
        "ticker": candidate["ticker"],
        "event_risk_0_10": risk,
        "earnings_imminent": earnings,
        "catalyst_bias": round(bias, 2),
        "red_flags": red_flags,
        "summary": summary,
    }


def run_catalyst_scout(
    day_date: str,
    candidate: Dict[str, Any],
    headlines: List[Dict[str, str]],
) -> Dict[str, Any]:
    t = candidate["ticker"]
    hl_lines = [f"- {h.get('title', '')} ({h.get('publisher', 'News')})" for h in (headlines or [])[:4]]
    hl_text = "\n".join(hl_lines) if hl_lines else "- No recent headlines available."

    prompt = (
        f"You are the Catalyst & Event Scout for a $7,000 US equity swing portfolio on {day_date}.\n"
        f"Evaluate candidate {t} ({candidate.get('name', t)}, {candidate.get('sector', '')}, bucket={candidate.get('bucket', '')}).\n"
        f"Quant context: price=${candidate.get('price')}, score={candidate.get('score')}/100, "
        f"RSI14={candidate.get('rsi14')}, ret_5d={candidate.get('ret_5d')}%, ATR%={candidate.get('atr_pct')}%, "
        f"action={candidate.get('action_type')}, proposed=${candidate.get('proposed_dollars')}.\n"
        f"Live Yahoo Finance headlines:\n{hl_text}\n\n"
        "Return strict JSON matching the schema:\n"
        "- event_risk_0_10: integer 0-10 (0=calm, 8-10=severe unpriced shock/scandal/crash risk)\n"
        "- earnings_imminent: true ONLY if headlines clearly indicate earnings/guidance within ~5 trading days\n"
        "- catalyst_bias: float -1.0 (bearish) to +1.0 (bullish)\n"
        "- red_flags: list of short strings (empty if none)\n"
        "- summary: 1-2 factual sentences grounded ONLY in the headlines and metrics above."
    )

    parsed, meta = call_gemini_json(
        prompt,
        max_output_tokens=380,
        temperature=0.1,
        role=f"catalyst_scout:{t}",
        response_schema=CatalystSchema,
    )

    if parsed:
        out = {
            "ticker": t,
            "event_risk_0_10": int(max(0, min(10, int(parsed.get("event_risk_0_10", 3))))),
            "earnings_imminent": bool(parsed.get("earnings_imminent", False)),
            "catalyst_bias": round(max(-1.0, min(1.0, float(parsed.get("catalyst_bias", 0.0)))), 2),
            "red_flags": [str(x)[:120] for x in (parsed.get("red_flags") or [])[:4]],
            "summary": str(parsed.get("summary", ""))[:320],
        }
    else:
        out = _deterministic_fallback(candidate, headlines)

    out["model_used"] = meta["model_used"]
    out["latency_ms"] = meta["latency_ms"]
    return out
