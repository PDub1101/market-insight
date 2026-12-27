"""
Market Insight v3.0 Multi-Agent Committee Orchestrator
Flow:
  Stage 0:   Deterministic Quant Proposals (from v3_engine.propose_v3_candidates)
  Stage 1A:  Catalyst & Event Scout (parallel per candidate)
  Stage 1B:  Macro & Exposure Strategist (parallel once/day)
  Stage 1.5: Deterministic Python Clamp & Short-Circuit Gate
             - Clamps target_invested_pct strictly within active regime bounds
             - Short-circuits VETO if event_risk >= 8 or imminent earnings on Swing stock
  Stage 2:   Devil's Advocate Risk Chair (APPROVE / HALF_SIZE / VETO)
"""

from __future__ import annotations

import concurrent.futures
import time
from typing import Any, Dict, List

from src.agents.catalyst_scout import run_catalyst_scout
from src.agents.macro_strategist import VALID_TILTS, run_macro_strategist
from src.agents.risk_chair import run_risk_chair

SIZE_MULT_MAP = {
    "APPROVE": 1.0,
    "HALF_SIZE": 0.5,
    "VETO": 0.0,
}


def _pick_summary_model(models_used: List[str]) -> str:
    live = [m for m in models_used if m and m != "deterministic_fallback"]
    return live[-1] if live else "deterministic_fallback"


def run_v3_committee(
    day_date: str,
    market_ribbon: List[Dict[str, Any]],
    regime: Dict[str, Any],
    proposals: Dict[str, Any],
    current_holdings: List[Dict[str, Any]],
    news_map: Dict[str, List[Dict[str, str]]],
    memory_v3: Dict[str, Any],
    closed_trades_v3: List[Dict[str, Any]],
) -> Dict[str, Any]:
    t_start = time.time()
    candidates = proposals.get("buy_candidates", []) or []
    learned_rules = (memory_v3 or {}).get("learned_rules", []) or []

    catalyst_reports: Dict[str, Dict[str, Any]] = {}
    chair_reports: Dict[str, Dict[str, Any]] = {}
    approved_modifiers: Dict[str, Dict[str, Any]] = {}
    short_circuited: List[str] = []
    models_used: List[str] = []
    total_calls = 0

    # Stage 1A (per candidate) + Stage 1B (Macro) in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(candidates) + 1)) as ex:
        fut_macro = ex.submit(run_macro_strategist, day_date, market_ribbon, regime, proposals)
        fut_scouts = {
            c["ticker"]: ex.submit(run_catalyst_scout, day_date, c, news_map.get(c["ticker"], []))
            for c in candidates
        }
        macro_out = fut_macro.result()
        total_calls += 1
        models_used.append(macro_out.get("model_used", "deterministic_fallback"))

        for ticker, fut in fut_scouts.items():
            scout_out = fut.result()
            catalyst_reports[ticker] = scout_out
            total_calls += 1
            models_used.append(scout_out.get("model_used", "deterministic_fallback"))

    # Stage 1.5: Deterministic Python Clamp & Short-Circuit Gate
    raw_target_inv = float(macro_out.get("target_invested_pct", 1.0 - regime["base_cash_pct"]))
    clamped_inv = round(max(float(regime["invested_min"]), min(float(regime["invested_max"]), raw_target_inv)), 3)
    tilt = str(macro_out.get("bucket_tilt", "BALANCED")).upper()
    if tilt not in VALID_TILTS:
        tilt = "BALANCED"

    surviving: List[Dict[str, Any]] = []
    for cand in candidates:
        t = cand["ticker"]
        cat = catalyst_reports[t]
        event_risk = int(cat.get("event_risk_0_10", 0))
        earnings_imm = bool(cat.get("earnings_imminent", False))
        if event_risk >= 8 or (earnings_imm and cand.get("bucket") == "Swing"):
            reason = (
                f"Stage 1.5 hard short-circuit VETO: event_risk={event_risk}/10"
                + (", imminent earnings on Swing position" if earnings_imm and cand.get("bucket") == "Swing" else "")
                + f". {cat.get('summary', '')}"
            )
            short_circuited.append(t)
            approved_modifiers[t] = {
                "verdict": "VETO",
                "size_mult": 0.0,
                "confidence": 88,
                "rule_id": "RULE-EVENT-SHORTCIRCUIT",
                "reasoning": reason,
                "short_circuited": True,
            }
            chair_reports[t] = {
                "ticker": t,
                "verdict": "VETO",
                "confidence": 88,
                "triggered_rule_id": "RULE-EVENT-SHORTCIRCUIT",
                "reasoning": reason,
                "model_used": "python_gate",
                "latency_ms": 0,
            }
        else:
            surviving.append(cand)

    # Stage 2: Risk Chair (Devil's Advocate) on surviving candidates
    if surviving:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(surviving))) as ex:
            fut_chairs = {
                c["ticker"]: ex.submit(
                    run_risk_chair,
                    day_date,
                    c,
                    catalyst_reports[c["ticker"]],
                    {**macro_out, "clamped_target_invested_pct": clamped_inv, "bucket_tilt": tilt},
                    current_holdings,
                    learned_rules,
                    closed_trades_v3,
                )
                for c in surviving
            }
            for t, fut in fut_chairs.items():
                ch_out = fut.result()
                chair_reports[t] = ch_out
                total_calls += 1
                models_used.append(ch_out.get("model_used", "deterministic_fallback"))
                verdict = ch_out.get("verdict", "APPROVE")
                approved_modifiers[t] = {
                    "verdict": verdict,
                    "size_mult": SIZE_MULT_MAP.get(verdict, 1.0),
                    "confidence": ch_out.get("confidence", 70),
                    "rule_id": ch_out.get("triggered_rule_id", "NONE"),
                    "reasoning": ch_out.get("reasoning", ""),
                    "short_circuited": False,
                }

    total_latency_ms = int(round((time.time() - t_start) * 1000))
    summary_model = _pick_summary_model(models_used)

    trace = {
        "mode": "LIVE_COMMITTEE",
        "date": day_date,
        "regime": regime,
        "macro_strategist": {
            **macro_out,
            "raw_target_invested_pct": raw_target_inv,
            "clamped_target_invested_pct": clamped_inv,
            "bucket_tilt": tilt,
        },
        "catalyst_scout": list(catalyst_reports.values()),
        "risk_chair": list(chair_reports.values()),
        "short_circuited_tickers": short_circuited,
        "candidates_reviewed": len(candidates),
        "vetoed_count": sum(1 for m in approved_modifiers.values() if m["verdict"] == "VETO"),
        "half_sized_count": sum(1 for m in approved_modifiers.values() if m["verdict"] == "HALF_SIZE"),
        "approved_count": sum(1 for m in approved_modifiers.values() if m["verdict"] == "APPROVE"),
        "models_used": models_used,
        "summary_model": summary_model,
        "total_calls": total_calls,
        "total_latency_ms": total_latency_ms,
    }

    return {
        "approved_modifiers": approved_modifiers,
        "macro_target_invested_pct": clamped_inv,
        "macro_bucket_tilt": tilt,
        "agent_trace": trace,
    }
