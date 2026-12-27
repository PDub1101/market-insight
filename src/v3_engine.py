"""
Market Insight v3.0 — Deterministic Quantitative & Portfolio Engine
====================================================================
Fixes the core failure modes diagnosed in Model v2.0:
  1. ATR(14) volatility-scaled stops (clamped 6%–14%) instead of flat -7%.
  2. Core index anchor exemption (SPY, QQQ governed by regime, not stops).
  3. 2-step soft breakdown exit (trim 50%, wait 3 trading days to confirm).
  4. Wide trailing stop (activates after +12% peak gain, trails max(8%, 2.5*ATR)).
  5. Smooth 3-tier market regime (UPTREND / TRANSITIONAL / DEFENSIVE) using SPY
     vs 20d/50d SMAs + VIX instead of binary SPY < 50d SMA.
  6. Dynamic position sizing (11% of equity, scale-ins allowed, 28% sector cap)
     with mandatory Core Re-Deployment Rule so cash never gets stranded at 78%.
  7. Independent adaptive_weights_v3 + honest realized vs. open win rates.
  8. Counterfactual Veto Ledger tracking & 5-trading-day grading.
"""

from __future__ import annotations

import statistics
from typing import Any, Dict, List, Optional, Tuple

CORE_INDEX_EXEMPT = {"SPY", "QQQ"}
DEFAULT_SECTOR_CAP_PCT = 0.28
DEFAULT_CORE_SPLIT = {
    "CORE": [("SPY", 0.50), ("QQQ", 0.30), ("SCHD", 0.20)],
    "BALANCED": [("SPY", 0.50), ("QQQ", 0.30), ("SCHD", 0.20)],
    "SWING": [("SPY", 0.35), ("QQQ", 0.50), ("SCHD", 0.15)],
    "DEFENSIVE": [("SPY", 0.35), ("QQQ", 0.10), ("SCHD", 0.55)],
}


def compute_sma(values: List[float], window: int) -> float:
    if not values:
        return 0.0
    subset = values[-window:] if len(values) >= window else values
    return sum(subset) / len(subset)


def compute_atr14(bars: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Compute 14-day Average True Range (ATR14), ATR%, and clamped stop%.
    Falls back to 2.5% of close if fewer than 15 bars exist.
    """
    if not bars:
        return {"atr14": 0.0, "atr_pct": 2.5, "stop_pct": -6.25}

    close = float(bars[-1]["close"])
    if len(bars) < 15 or close <= 0:
        atr_pct = 2.5
        atr14 = round(close * (atr_pct / 100.0), 4)
        stop_pct = -round(min(14.0, max(6.0, 2.5 * atr_pct)), 2)
        return {"atr14": atr14, "atr_pct": round(atr_pct, 2), "stop_pct": stop_pct}

    trs: List[float] = []
    for i in range(1, len(bars)):
        hi = float(bars[i].get("high", bars[i]["close"]))
        lo = float(bars[i].get("low", bars[i]["close"]))
        prev_c = float(bars[i - 1]["close"])
        tr = max(hi - lo, abs(hi - prev_c), abs(lo - prev_c))
        trs.append(tr)

    recent_trs = trs[-14:]
    atr14 = sum(recent_trs) / len(recent_trs)
    atr_pct = (atr14 / close) * 100.0
    stop_pct = -min(14.0, max(6.0, 2.5 * atr_pct))
    return {
        "atr14": round(atr14, 4),
        "atr_pct": round(atr_pct, 2),
        "stop_pct": round(stop_pct, 2),
    }


def classify_market_regime(
    spy_bars: List[Dict[str, Any]],
    vix_level: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Smooth 3-tier market regime using SPY vs 20d/50d SMAs and VIX.
    Returns tier name, base target_cash_pct, and allowed cash bounds for Macro Strategist.
    """
    closes = [float(b["close"]) for b in spy_bars] if spy_bars else [500.0]
    spy_price = closes[-1]
    sma20 = compute_sma(closes, 20)
    sma50 = compute_sma(closes, 50)

    if spy_price > sma50 and spy_price > sma20:
        tier = "UPTREND"
        base_cash = 0.07
        cash_min, cash_max = 0.05, 0.15
    elif (spy_price < sma50 and spy_price > sma20) or (spy_price > sma50 and spy_price < sma20):
        tier = "TRANSITIONAL"
        base_cash = 0.18
        cash_min, cash_max = 0.10, 0.25
    else:
        # Below both 20d and 50d SMAs
        if vix_level is not None and vix_level > 20.0:
            tier = "DEFENSIVE"
            base_cash = 0.32
            cash_min, cash_max = 0.25, 0.45
        elif spy_price < sma50 * 0.96:
            tier = "DEFENSIVE"
            base_cash = 0.32
            cash_min, cash_max = 0.25, 0.45
        else:
            tier = "TRANSITIONAL"
            base_cash = 0.22
            cash_min, cash_max = 0.10, 0.25

    return {
        "tier": tier,
        "base_cash_pct": base_cash,
        "cash_min": cash_min,
        "cash_max": cash_max,
        "invested_min": round(1.0 - cash_max, 2),
        "invested_max": round(1.0 - cash_min, 2),
        "spy_price": round(spy_price, 2),
        "spy_sma20": round(sma20, 2),
        "spy_sma50": round(sma50, 2),
        "vix_level": round(float(vix_level), 2) if vix_level is not None else None,
    }


def compute_adaptive_weights_v3(
    day_date: str,
    recs_v3: List[Dict[str, Any]],
    closed_trades_v3: List[Dict[str, Any]],
    current_prices: Dict[str, float],
    spy_sma50: float,
) -> Dict[str, Any]:
    """
    Self-learning factor weights computed EXCLUSIVELY from v3's own history.
    Never reads v1 recommendations.
    """
    prior_buys = [r for r in recs_v3 if r.get("date", "") < day_date and r.get("action") in ("BUY", "SCALE")]
    prior_closed = [c for c in closed_trades_v3 if c.get("date", "") < day_date]

    if not prior_buys and not prior_closed:
        return {
            "trend_weight": 1.00,
            "dip_rsi_weight": 1.00,
            "rel_strength_weight": 1.00,
            "breakout_vol_weight": 1.00,
            "buy_threshold": 68.0,
            "cooldown_tickers": [],
            "spy_sma50": spy_sma50,
            "learning_note": "v3.0 Independent Baseline: All 4 factor weights at 1.00x (Buy threshold: 68.0/100; learns strictly from v3 trades).",
        }

    setup_returns: Dict[str, List[float]] = {"trend": [], "dip": [], "breakout": []}
    cooldown_tickers: List[str] = []
    wins = 0
    total_eval = 0

    for c in prior_closed:
        ret_pct = float(c.get("realized_pnl_pct", 0.0))
        total_eval += 1
        if ret_pct > 0:
            wins += 1
        t = c.get("ticker", "")
        if ret_pct <= -4.0 and t not in CORE_INDEX_EXEMPT and t not in cooldown_tickers:
            cooldown_tickers.append(t)
        tag = c.get("setup_tag", "")
        if "Dip" in tag or "Pullback" in tag or "Oversold" in tag:
            setup_returns["dip"].append(ret_pct)
        elif "Breakout" in tag:
            setup_returns["breakout"].append(ret_pct)
        else:
            setup_returns["trend"].append(ret_pct)

    for r in prior_buys:
        t = r.get("ticker", "")
        rp = float(r.get("rec_price", 0.0) or 0.0)
        now_p = float(current_prices.get(t, rp))
        ret_pct = ((now_p - rp) / rp) * 100.0 if rp > 0 else 0.0
        total_eval += 1
        if ret_pct > 0:
            wins += 1
        tag = r.get("setup_tag", "")
        if "Dip" in tag or "Pullback" in tag or "Oversold" in tag:
            setup_returns["dip"].append(ret_pct)
        elif "Breakout" in tag:
            setup_returns["breakout"].append(ret_pct)
        else:
            setup_returns["trend"].append(ret_pct)

    win_rate = (wins / total_eval * 100.0) if total_eval > 0 else 50.0

    def adj(rets: List[float]) -> float:
        if not rets:
            return 1.00
        return round(max(0.80, min(1.25, 1.00 + statistics.mean(rets) * 0.06)), 2)

    trend_w = adj(setup_returns["trend"])
    dip_w = adj(setup_returns["dip"])
    breakout_w = adj(setup_returns["breakout"])
    rel_w = round(1.10 if win_rate < 50.0 else (1.05 if win_rate < 60.0 else 1.00), 2)
    buy_thresh = 70.5 if win_rate < 45.0 else (69.0 if win_rate < 55.0 else 67.5)

    return {
        "trend_weight": trend_w,
        "dip_rsi_weight": dip_w,
        "rel_strength_weight": rel_w,
        "breakout_vol_weight": breakout_w,
        "buy_threshold": buy_thresh,
        "cooldown_tickers": cooldown_tickers[:4],
        "spy_sma50": spy_sma50,
        "learning_note": (
            f"v3.0 Independent Learning (Win rate {win_rate:.0f}% across {total_eval} v3 evaluations): "
            f"Trend {trend_w:.2f}x, Dip {dip_w:.2f}x, RelStr {rel_w:.2f}x, Breakout {breakout_w:.2f}x. "
            f"BUY threshold: {buy_thresh}/100."
        ),
    }


def compute_v3_sector_weights(
    positions: Dict[str, Dict[str, Any]],
    cash: float,
    price_map: Dict[str, float],
) -> Dict[str, float]:
    total = cash + sum(
        pos["shares"] * price_map.get(t, pos["avg_entry_price"])
        for t, pos in positions.items()
    )
    if total <= 0:
        return {}
    sector_vals: Dict[str, float] = {}
    for t, pos in positions.items():
        sec = pos.get("sector", "Other")
        val = pos["shares"] * price_map.get(t, pos["avg_entry_price"])
        sector_vals[sec] = sector_vals.get(sec, 0.0) + val
    return {sec: round(v / total, 4) for sec, v in sorted(sector_vals.items(), key=lambda x: -x[1])}


def compute_v3_win_rates(
    closed_trades: List[Dict[str, Any]],
    holdings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Honest separated win-rate metrics:
      - realized_win_rate: closed lots where realized_pnl_dollars > 0 (never hardcodes TRIM as win).
      - open_win_rate: currently held lots where market_value > cost_basis.
    """
    realized_total = len(closed_trades)
    realized_wins = sum(1 for c in closed_trades if float(c.get("realized_pnl_dollars", 0.0)) > 0.0)
    realized_pnl_total = round(sum(float(c.get("realized_pnl_dollars", 0.0)) for c in closed_trades), 2)
    realized_wr = round((realized_wins / realized_total) * 100.0, 1) if realized_total > 0 else None

    open_total = len(holdings)
    open_wins = sum(1 for h in holdings if float(h.get("pnl_dollars", 0.0)) > 0.0)
    open_wr = round((open_wins / open_total) * 100.0, 1) if open_total > 0 else 0.0

    return {
        "realized_win_rate": realized_wr,
        "realized_trades_count": realized_total,
        "realized_wins_count": realized_wins,
        "realized_pnl_total": realized_pnl_total,
        "open_win_rate": open_wr,
        "open_positions_count": open_total,
        "open_wins_count": open_wins,
    }


def propose_v3_candidates(
    day_index: int,
    positions: Dict[str, Dict[str, Any]],
    cash: float,
    scored_stocks: List[Dict[str, Any]],
    atr_map: Dict[str, Dict[str, float]],
    regime: Dict[str, Any],
    adaptive_weights_v3: Dict[str, Any],
    last_exit_dates: Dict[str, int],
    max_buy_candidates: int = 4,
) -> Dict[str, Any]:
    """
    Stage 0 deterministic candidate generator (no trades booked yet).
    Returns proposed exits/trims and top eligible BUY/SCALE candidates for the multi-agent committee.
    """
    by_ticker = {s["ticker"]: s for s in scored_stocks}
    price_map = {s["ticker"]: s["price"] for s in scored_stocks}
    total_val = cash + sum(
        pos["shares"] * price_map.get(t, pos["avg_entry_price"])
        for t, pos in positions.items()
    )
    sector_weights = compute_v3_sector_weights(positions, cash, price_map)
    buy_thresh = float(adaptive_weights_v3.get("buy_threshold", 68.0))

    target_cash_pct = regime["base_cash_pct"]
    deployable = max(0.0, cash - total_val * target_cash_pct)

    buy_candidates: List[Dict[str, Any]] = []
    if deployable >= max(150.0, total_val * 0.025):
        ranked = sorted(scored_stocks, key=lambda x: x["score"], reverse=True)
        for s in ranked:
            t = s["ticker"]
            if t in last_exit_dates and (day_index - last_exit_dates[t]) < 4:
                continue
            if not (s["signal"] == "BUY" and s["score"] >= buy_thresh and s["rsi14"] <= 68 and s["price"] >= s["sma50"] * 0.98):
                continue

            cur_pos = positions.get(t)
            cur_val = cur_pos["shares"] * s["price"] if cur_pos else 0.0
            cur_w = (cur_val / total_val) if total_val > 0 else 0.0
            max_w = float(s.get("max_weight", 0.12))
            if cur_w >= max_w - 0.015:
                continue

            sec = s.get("sector", "Other")
            sec_w = sector_weights.get(sec, 0.0)
            if sec_w >= DEFAULT_SECTOR_CAP_PCT - 0.01:
                continue

            base_tranche = total_val * 0.11
            max_add_by_ticker = max(0.0, (max_w - cur_w) * total_val)
            max_add_by_sector = max(0.0, (DEFAULT_SECTOR_CAP_PCT - sec_w) * total_val)
            proposed_dollars = round(min(base_tranche, max_add_by_ticker, max_add_by_sector, deployable), 2)
            if proposed_dollars < 150.0:
                continue

            atr_info = atr_map.get(t, {"atr14": 0.0, "atr_pct": 2.5, "stop_pct": -6.25})
            buy_candidates.append(
                {
                    "ticker": t,
                    "name": s["name"],
                    "sector": sec,
                    "bucket": s["bucket"],
                    "action_type": "SCALE" if cur_pos else "BUY",
                    "price": s["price"],
                    "score": s["score"],
                    "rsi14": s["rsi14"],
                    "ret_5d": s["ret_5d"],
                    "sma50": s["sma50"],
                    "setup_tag": s["setup_tag"],
                    "atr_pct": atr_info["atr_pct"],
                    "stop_pct": atr_info["stop_pct"],
                    "proposed_dollars": proposed_dollars,
                    "current_weight_pct": round(cur_w * 100.0, 2),
                    "post_trade_sector_pct": round(((sec_w * total_val + proposed_dollars) / total_val) * 100.0, 2) if total_val > 0 else 0.0,
                    "reason": s.get("reason", ""),
                }
            )
            if len(buy_candidates) >= max_buy_candidates:
                break

    return {
        "total_equity": round(total_val, 2),
        "cash": round(cash, 2),
        "cash_pct": round((cash / total_val) * 100.0, 2) if total_val > 0 else 0.0,
        "sector_weights": sector_weights,
        "buy_candidates": buy_candidates,
    }


def apply_daily_rebalance_v3(
    day_date: str,
    day_index: int,
    positions: Dict[str, Dict[str, Any]],
    cash: float,
    scored_stocks: List[Dict[str, Any]],
    atr_map: Dict[str, Dict[str, float]],
    regime: Dict[str, Any],
    adaptive_weights_v3: Dict[str, Any],
    recommendations_log: List[Dict[str, Any]],
    closed_trades: List[Dict[str, Any]],
    last_exit_dates: Dict[str, int],
    veto_ledger: List[Dict[str, Any]],
    committee_modifiers: Optional[Dict[str, Dict[str, Any]]] = None,
    macro_target_invested_pct: Optional[float] = None,
    macro_bucket_tilt: str = "BALANCED",
) -> Tuple[Dict[str, Dict[str, Any]], float, List[Dict[str, Any]], Dict[str, int], List[Dict[str, Any]]]:
    """
    Executes Model v3.0 daily rebalancing with committee modifiers applied PRE-TRADE.
    Returns (positions, cash, todays_actions, last_exit_dates, vetoed_today).
    """
    by_ticker = {s["ticker"]: s for s in scored_stocks}
    price_map = {s["ticker"]: s["price"] for s in scored_stocks}
    todays_actions: List[Dict[str, Any]] = []
    vetoed_today: List[Dict[str, Any]] = []

    # 1. Daily compounding cash interest (4.50% APY / 252 trading days)
    cash = round(cash * (1.0 + (0.045 / 252.0)), 2)

    # Determine clamped target cash percentage from regime + macro strategist
    if macro_target_invested_pct is not None:
        clamped_invested = max(regime["invested_min"], min(regime["invested_max"], float(macro_target_invested_pct)))
        target_cash_pct = round(1.0 - clamped_invested, 4)
    else:
        target_cash_pct = float(regime["base_cash_pct"])

    # 2. Manage open positions (Core index anchors exempt from single-stock stops!)
    for t, pos in list(positions.items()):
        st = by_ticker.get(t)
        if not st:
            continue
        curr_p = float(st["price"])
        hw = float(pos.get("high_watermark", pos.get("avg_entry_price", curr_p)))
        if curr_p > hw:
            hw = curr_p
        pos["high_watermark"] = hw

        if t in CORE_INDEX_EXEMPT:
            continue

        avg_entry = float(pos["avg_entry_price"])
        gain_pct = ((curr_p - avg_entry) / avg_entry) * 100.0 if avg_entry > 0 else 0.0
        dd_from_peak = ((curr_p - hw) / hw) * 100.0 if hw > 0 else 0.0

        atr_info = atr_map.get(t, {"atr14": 0.0, "atr_pct": 2.5, "stop_pct": -6.25})
        hard_stop_pct = float(atr_info["stop_pct"])  # negative, e.g. -8.5
        trail_dist_pct = max(8.0, 2.5 * float(atr_info["atr_pct"]))

        def _book_exit(action_type: str, shares_to_sell: float, reason_text: str, delete_pos: bool) -> None:
            nonlocal cash
            shares_to_sell = round(min(pos["shares"], shares_to_sell), 6)
            if shares_to_sell <= 0:
                return
            proceeds = round(shares_to_sell * curr_p, 2)
            cost_sold = round(shares_to_sell * avg_entry, 2)
            realized_pnl = round(proceeds - cost_sold, 2)
            realized_pnl_pct = round((realized_pnl / cost_sold) * 100.0, 2) if cost_sold > 0 else 0.0
            cash = round(cash + proceeds, 2)

            if delete_pos or shares_to_sell >= pos["shares"] - 1e-6:
                del positions[t]
                last_exit_dates[t] = day_index
            else:
                pos["shares"] = round(pos["shares"] - shares_to_sell, 6)
                pos["cost_basis"] = round(pos["shares"] * avg_entry, 2)

            rec = {
                "id": f"{day_date}-V3-{action_type}-{t}",
                "date": day_date,
                "action": action_type,
                "ticker": t,
                "name": pos["name"],
                "sector": pos["sector"],
                "setup_tag": st["setup_tag"],
                "rec_price": curr_p,
                "avg_entry_at_exit": round(avg_entry, 2),
                "rec_dollars": proceeds,
                "realized_pnl_dollars": realized_pnl,
                "realized_pnl_pct": realized_pnl_pct,
                "shares": shares_to_sell,
                "score": st["score"],
                "reason": reason_text,
            }
            todays_actions.append(rec)
            recommendations_log.append(rec)
            closed_trades.append(rec)

        # 2a. Hard ATR volatility stop
        if gain_pct <= hard_stop_pct:
            _book_exit(
                "STOP_LOSS",
                pos["shares"],
                f"ATR stop ({hard_stop_pct:.1f}%) triggered at ${curr_p:.2f} (PnL: {gain_pct:+.1f}%, ATR {atr_info['atr_pct']:.1f}%)",
                delete_pos=True,
            )
            continue

        # 2b. Wide trailing stop (only activates after >= +12% peak unrealized gain)
        if hw >= avg_entry * 1.12 and dd_from_peak <= -trail_dist_pct:
            _book_exit(
                "TRAILING_STOP",
                pos["shares"],
                f"Wide trailing stop (-{trail_dist_pct:.1f}% from ${hw:.2f} peak) at ${curr_p:.2f} (PnL: {gain_pct:+.1f}%)",
                delete_pos=True,
            )
            continue

        # 2c. 2-step soft breakdown exit
        pending_day = pos.get("pending_exit_day")
        if pending_day is not None:
            if (day_index - int(pending_day)) >= 3:
                if st["score"] < 45.0:
                    _book_exit(
                        "EXIT",
                        pos["shares"],
                        f"Confirmed 2-step breakdown (3d post-trim, score {st['score']:.1f}) at ${curr_p:.2f} (PnL: {gain_pct:+.1f}%)",
                        delete_pos=True,
                    )
                    continue
                else:
                    pos["pending_exit_day"] = None
                    pos.pop("pending_exit_date", None)
        elif st["score"] < 42.0 and gain_pct < -2.0:
            pos["pending_exit_day"] = day_index
            pos["pending_exit_date"] = day_date
            _book_exit(
                "SOFT_TRIM",
                pos["shares"] * 0.50,
                f"Step 1 soft breakdown: trimmed 50% (score {st['score']:.1f}, PnL {gain_pct:+.1f}%); watching 3d before full exit",
                delete_pos=False,
            )
            continue

        # 2d. Profit trim on extreme overextension
        if gain_pct >= 18.0 and st["rsi14"] >= 78.0:
            trim_sh = pos["shares"] * 0.33
            if trim_sh * curr_p >= 60.0:
                _book_exit(
                    "PROFIT_TRIM",
                    trim_sh,
                    f"Took 33% partial profit at ${curr_p:.2f} (+{gain_pct:.1f}%, RSI {st['rsi14']:.1f})",
                    delete_pos=False,
                )

    # 3. Single-stock BUY / SCALE execution with pre-trade committee modifiers
    total_val = cash + sum(
        pos["shares"] * price_map.get(t, pos["avg_entry_price"])
        for t, pos in positions.items()
    )
    sector_weights = compute_v3_sector_weights(positions, cash, price_map)
    buy_thresh = float(adaptive_weights_v3.get("buy_threshold", 68.0))
    mods = committee_modifiers or {}

    proposals = propose_v3_candidates(
        day_index=day_index,
        positions=positions,
        cash=cash,
        scored_stocks=scored_stocks,
        atr_map=atr_map,
        regime={**regime, "base_cash_pct": target_cash_pct},
        adaptive_weights_v3=adaptive_weights_v3,
        last_exit_dates=last_exit_dates,
        max_buy_candidates=4,
    )

    deployable = max(0.0, cash - total_val * target_cash_pct)

    def _buy_shares(cand_stock: Dict[str, Any], dollars: float, action_label: str, reason_suffix: str) -> bool:
        nonlocal cash, deployable
        dollars = round(min(dollars, deployable, cash), 2)
        if dollars < 120.0:
            return False
        t = cand_stock["ticker"]
        p = float(cand_stock["price"])
        sh = round(dollars / p, 6)
        actual_cost = round(sh * p, 2)
        if actual_cost <= 0 or actual_cost > cash:
            return False
        cash = round(cash - actual_cost, 2)
        deployable = max(0.0, round(deployable - actual_cost, 2))
        if t in positions:
            old = positions[t]
            new_sh = round(old["shares"] + sh, 6)
            new_cost = round(old["cost_basis"] + actual_cost, 2)
            old["shares"] = new_sh
            old["cost_basis"] = new_cost
            old["avg_entry_price"] = round(new_cost / new_sh, 2)
            old["high_watermark"] = max(float(old.get("high_watermark", p)), p)
        else:
            positions[t] = {
                "ticker": t,
                "name": cand_stock["name"],
                "sector": cand_stock["sector"],
                "bucket": cand_stock["bucket"],
                "shares": sh,
                "avg_entry_price": p,
                "cost_basis": actual_cost,
                "entry_date": day_date,
                "high_watermark": p,
            }
        rec = {
            "id": f"{day_date}-V3-{action_label}-{t}",
            "date": day_date,
            "action": action_label,
            "ticker": t,
            "name": cand_stock["name"],
            "sector": cand_stock["sector"],
            "setup_tag": cand_stock["setup_tag"],
            "rec_price": p,
            "rec_dollars": actual_cost,
            "shares": sh,
            "score": cand_stock["score"],
            "reason": reason_suffix,
        }
        todays_actions.append(rec)
        recommendations_log.append(rec)
        # Update sector weight tracker
        sec = cand_stock["sector"]
        sector_weights[sec] = sector_weights.get(sec, 0.0) + (actual_cost / total_val if total_val > 0 else 0.0)
        return True

    for cand in proposals["buy_candidates"]:
        t = cand["ticker"]
        st = by_ticker.get(t)
        if not st:
            continue
        mod = mods.get(t, {"verdict": "APPROVE", "size_mult": 1.0, "rule_id": "NONE", "reasoning": "Quant approved"})
        verdict = mod.get("verdict", "APPROVE")
        size_mult = float(mod.get("size_mult", 1.0))

        if verdict == "VETO" or size_mult <= 0.0:
            veto_entry = {
                "id": f"{day_date}-VETO-{t}",
                "date": day_date,
                "day_index": day_index,
                "ticker": t,
                "name": cand["name"],
                "veto_price": cand["price"],
                "skipped_notional": cand["proposed_dollars"],
                "rule_id": mod.get("rule_id", "COMMITTEE_VETO"),
                "reasoning": mod.get("reasoning", "Blocked by Multi-Agent Risk Committee."),
                "status": "PENDING_5D",
                "graded": False,
                "price_5d": None,
                "veto_return_pct": None,
                "veto_alpha_dollars": None,
            }
            veto_ledger.append(veto_entry)
            vetoed_today.append(veto_entry)
            continue

        scaled_dollars = round(cand["proposed_dollars"] * size_mult, 2)
        label = cand["action_type"]
        verdict_note = f"Committee: {verdict}" + (f" ({mod.get('rule_id')})" if mod.get("rule_id") not in (None, "", "NONE") else "")
        _buy_shares(
            st,
            scaled_dollars,
            label,
            f"{label} (${scaled_dollars:.2f}) at ${st['price']:.2f} — {cand['setup_tag']} • {verdict_note}",
        )

    # 4. MANDATORY CORE RE-DEPLOYMENT RULE (Anti-Cash-Trap)
    total_val = cash + sum(
        pos["shares"] * price_map.get(t, pos["avg_entry_price"])
        for t, pos in positions.items()
    )
    cash_pct = (cash / total_val) if total_val > 0 else 0.0
    if cash_pct > target_cash_pct + 0.10:
        excess_cash = max(0.0, cash - total_val * target_cash_pct)
        deploy_core = min(deployable, excess_cash * 0.50)
        if deploy_core >= 200.0:
            tilt_key = macro_bucket_tilt if macro_bucket_tilt in DEFAULT_CORE_SPLIT else "BALANCED"
            split = DEFAULT_CORE_SPLIT[tilt_key]
            for core_sym, w in split:
                st_core = by_ticker.get(core_sym)
                if not st_core:
                    continue
                slice_amt = round(deploy_core * w, 2)
                if slice_amt >= 120.0:
                    _buy_shares(
                        st_core,
                        slice_amt,
                        "CORE_REDEPLOY",
                        f"Anti-cash-trap core re-deploy (${slice_amt:.2f}, tilt={tilt_key}, cash was {cash_pct*100:.1f}% vs {target_cash_pct*100:.0f}% target)",
                    )

    return positions, cash, todays_actions, last_exit_dates, vetoed_today


def grade_matured_vetoes(
    day_index: int,
    veto_ledger: List[Dict[str, Any]],
    price_map: Dict[str, float],
    maturity_days: int = 5,
) -> float:
    """
    Grades ungraded vetoes aged >= 5 trading days against current market close.
    Positive veto_alpha_dollars means the veto SAVED money (stock fell after veto).
    Returns cumulative graded veto alpha dollars.
    """
    cum_alpha = 0.0
    for v in veto_ledger:
        if not v.get("graded", False):
            v_idx = int(v.get("day_index", day_index))
            if (day_index - v_idx) >= maturity_days:
                t = v["ticker"]
                v_price = float(v.get("veto_price", 0.0) or 0.0)
                curr_p = float(price_map.get(t, v_price))
                notional = float(v.get("skipped_notional", 0.0) or 0.0)
                if v_price > 0:
                    ret_pct = ((curr_p - v_price) / v_price) * 100.0
                    alpha_d = notional * ((v_price - curr_p) / v_price)
                else:
                    ret_pct = 0.0
                    alpha_d = 0.0
                v["price_5d"] = round(curr_p, 2)
                v["veto_return_pct"] = round(ret_pct, 2)
                v["veto_alpha_dollars"] = round(alpha_d, 2)
                v["graded"] = True
                v["status"] = "SAVED" if alpha_d > 0 else ("COST" if alpha_d < 0 else "FLAT")
        if v.get("graded", False) and v.get("veto_alpha_dollars") is not None:
            cum_alpha += float(v["veto_alpha_dollars"])
    return round(cum_alpha, 2)
