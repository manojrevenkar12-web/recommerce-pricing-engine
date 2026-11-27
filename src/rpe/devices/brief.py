"""The weekly pricing brief for Commercial: which buy offers and prices moved, and why, in plain
words, with the uncertainty. It is written from the engine's decision log, so every number in it
comes from a decision that was actually taken.

By default the brief is a template. With ANTHROPIC_API_KEY set, Claude rewrites it for readability;
the rewrite is kept only if every number in it appears in the facts it was given (a grounding check),
otherwise the template is used and the reason is logged."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Any

import numpy as np
import pandas as pd


def pick_week(log: pd.DataFrame) -> int:
    """The week with the most devices whose successor launches within one to three weeks."""
    near = log[(log.weeks_to_successor >= 1) & (log.weeks_to_successor <= 3) & np.isfinite(log.ref)]
    if near.empty:
        return int(log.week.max())
    return int(near.groupby("week").size().idxmax())


def facts(log: pd.DataFrame, week: int, top: int = 5) -> dict[str, Any]:
    now = log[(log.week == week) & np.isfinite(log.ref)].set_index("m")
    prev = log[(log.week == week - 1) & np.isfinite(log.ref)].set_index("m")
    df = now.join(prev[["offer", "buy", "x"]], rsuffix="_prev", how="left")
    df["offer_change"] = df.offer / df.offer_prev - 1
    df["stopped"] = (df.buy_prev.fillna(False).astype(bool)) & (~df.buy.astype(bool))
    near = (df.weeks_to_successor >= 0) & (df.weeks_to_successor <= 4)
    df["score"] = near * 2.0 + df.stopped * 1.0 + df.offer_change.abs().fillna(0)
    rows = []
    for _, r in df.sort_values("score", ascending=False).head(top).iterrows():
        rows.append(
            {
                "device": str(r["name"]),
                "category": str(r["category"]),
                "offer_eur": None if not np.isfinite(r.offer) else round(float(r.offer)),
                "offer_prev_eur": None if not np.isfinite(r.offer_prev) else round(float(r.offer_prev)),
                "buying": bool(r.buy),
                "was_buying": bool(r.buy_prev) if pd.notna(r.buy_prev) else None,
                "sell_vs_lowest_competitor_pct": round(100 * (float(r.x) - 1)),
                "weeks_to_successor_launch": None if not np.isfinite(r.weeks_to_successor) else int(r.weeks_to_successor),
                "expected_resale_change_pct": round(100 * (float(r.path_at_sale) - 1)),
                "pessimistic_resale_change_pct": round(100 * (float(r.path10_at_sale) - 1)),
                "weeks_until_sold": round(float(r.sell_weeks)),
                "stock_cover_weeks": round(float(r.cover)),
            }
        )
    return {
        "week": week,
        "date": str(now["date"].iloc[0]) if "date" in now and len(now) else "",
        "devices": rows,
        "buying_devices": int(now.buy.sum()),
        "live_devices": len(now),
    }


def template(f: dict[str, Any]) -> str:
    out = [
        f"# Pricing brief, week of {f['date']}",
        "",
        f"Buying {f['buying_devices']} of {f['live_devices']} devices this week. The moves that matter:",
        "",
    ]
    for d in f["devices"]:
        parts = []
        if d["was_buying"] and not d["buying"]:
            parts.append(f"**stopped buying** (last week's offer {d['offer_prev_eur']} EUR)")
        elif d["offer_eur"] is not None and d["offer_prev_eur"] is not None and d["offer_eur"] != d["offer_prev_eur"]:
            parts.append(f"offer {d['offer_prev_eur']} -> {d['offer_eur']} EUR")
        elif d["offer_eur"] is not None:
            parts.append(f"offer {d['offer_eur']} EUR")
        why = []
        if d["weeks_to_successor_launch"] is not None and 0 <= d["weeks_to_successor_launch"] <= 8:
            why.append(f"its successor launches in {d['weeks_to_successor_launch']} weeks")
        why.append(
            f"a device bought now sells in about {d['weeks_until_sold']} weeks, when the forecast resale is "
            f"{d['expected_resale_change_pct']:+d}% from today ({d['pessimistic_resale_change_pct']:+d}% in a bad case)"
        )
        if d["stock_cover_weeks"] > 8:
            why.append(f"{d['stock_cover_weeks']} weeks of stock on hand")
        price = f"selling at {d['sell_vs_lowest_competitor_pct']:+d}% vs the lowest competitor"
        out.append(f"- **{d['device']}** ({d['category']}): {'; '.join(parts)}; {price}. Why: {'; '.join(why)}.")
    out += ["", "Numbers are the engine's decisions this week; ranges are its P10 forecasts, not guarantees."]
    return "\n".join(out)


NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> set[str]:
    return {n.replace(",", "").lstrip("+") for n in NUM.findall(text)}


def grounded(text: str, f: dict[str, Any]) -> tuple[bool, list[str]]:
    """Every number in `text` must appear in the facts (or be a small count like 1-10)."""
    allowed = numbers_in(json.dumps(f)) | numbers_in(template(f)) | {str(i) for i in range(0, 11)}
    allowed |= {a.lstrip("-") for a in allowed}
    bad = sorted(n for n in numbers_in(text) if n not in allowed and n.lstrip("-") not in allowed)
    return (not bad), bad


def with_claude(f: dict[str, Any], model: str = "claude-sonnet-4-5") -> tuple[str, str]:
    """(brief, source). Falls back to the template without a key, on error, or when ungrounded."""
    base = template(f)
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return base, "template (no API key)"
    prompt = (
        "Rewrite this pricing brief for a Commercial manager: short, plain, no new numbers, keep every number exactly as given. "
        "Facts (JSON):\n" + json.dumps(f) + "\n\nDraft:\n" + base
    )
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps({"model": model, "max_tokens": 900, "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            text = json.loads(r.read())["content"][0]["text"]
    except Exception as e:  # network, quota, format
        return base, f"template (Claude call failed: {type(e).__name__})"
    ok, bad = grounded(text, f)
    return (text, "claude (grounded)") if ok else (base, f"template (Claude introduced numbers not in the facts: {bad[:5]})")
