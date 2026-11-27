"""The quarter plan: which backlog items to take on, given the team's capacity, the dependencies
and the value each item is worth. Measured values come from the evaluation (simulated EUR, scaled
to a quarter); others are the team's estimates and are marked as such.

Every subset of the backlog that respects the dependencies and fits the capacity is scored
(expected value = value x confidence); the best one is the plan. The plan also says what did not fit
and why, and what one more data scientist would add."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from rpe.config import load

QUARTER_PER_26W = 13 / 26


def capacity(cfg: dict[str, Any], extra_ds: int = 0) -> float:
    t = cfg["team"]
    weeks = float(cfg["weeks"])
    ds = (t["senior_data_scientists"] + extra_ds) * t["focus"] * weeks
    lead = t["lead_hands_on"] * weeks
    return round((ds + lead) * (1 - float(cfg["run_the_business"])), 1)


def values(cfg: dict[str, Any], measured: dict[str, float]) -> list[dict[str, Any]]:
    """Backlog items with value (EUR per quarter) and where it came from."""
    out = []
    for it in cfg["backlog"]:
        src = it.get("measured")
        if src == "enabler":
            v, kind = 0.0, "enabler"
        elif src and src in measured:
            v, kind = measured[src] * QUARTER_PER_26W, "measured (simulated)"
        else:
            v, kind = float(it.get("value_estimate", 0.0)), "estimate"
        conf = float(it.get("confidence", cfg.get("confidence_default", 0.7)))
        out.append({**it, "value": round(v, 0), "value_kind": kind, "confidence": conf, "expected": round(v * conf, 0)})
    return out


def best_plan(items: list[dict[str, Any]], cap: float) -> list[str]:
    ids = [i["id"] for i in items]
    by = {i["id"]: i for i in items}
    best: tuple[float, float, tuple[str, ...]] = (-1.0, 0.0, ())
    for k in range(len(ids) + 1):
        for combo in combinations(ids, k):
            s = set(combo)
            if any(d not in s for c in combo for d in by[c].get("depends_on", [])):
                continue
            effort = sum(by[c]["effort"] for c in combo)
            if effort > cap:
                continue
            val = sum(by[c]["expected"] for c in combo)
            # more value first; at equal value, less effort
            if (val, -effort) > (best[0], -best[1]):
                best = (val, effort, combo)
    return list(best[2])


def plan(measured: dict[str, float], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = cfg or load("team")
    cap = capacity(cfg)
    items = values(cfg, measured)
    chosen = best_plan(items, cap)
    by = {i["id"]: i for i in items}
    used = sum(by[c]["effort"] for c in chosen)
    deferred = []
    for it in items:
        if it["id"] in chosen:
            continue
        missing = [d for d in it.get("depends_on", []) if d not in chosen]
        if missing:
            why = f"needs {', '.join(missing)} first"
        elif it["effort"] > cap - used:
            why = f"does not fit: {it['effort']} weeks, {round(cap - used, 1)} left"
        else:
            why = "worth less per week than what was chosen"
        deferred.append({**it, "why": why})
    plus = best_plan(items, capacity(cfg, 1))
    gain = sum(by[c]["expected"] for c in plus) - sum(by[c]["expected"] for c in chosen)
    order = sorted(chosen, key=lambda c: (len(by[c].get("depends_on", [])), -by[c]["expected"] / by[c]["effort"]))
    return {
        "quarter": cfg["quarter"],
        "capacity_weeks": cap,
        "used_weeks": used,
        "chosen": [by[c] for c in order],
        "deferred": deferred,
        "expected_value": sum(by[c]["expected"] for c in chosen),
        "one_more_data_scientist": {
            "capacity_weeks": capacity(cfg, 1),
            "adds": [c for c in plus if c not in chosen],
            "extra_expected_value": gain,
        },
    }


def markdown(p: dict[str, Any]) -> str:
    def eur(x: float) -> str:
        return f"{x:,.0f} EUR"

    lines = [
        f"# Data science plan, {p['quarter']}",
        "",
        f"Capacity: **{p['capacity_weeks']} data-scientist weeks** after support, reviews and run-the-business "
        f"(config/team.yaml). Planned: {p['used_weeks']} weeks, expected value **{eur(p['expected_value'])}** per quarter "
        "(value x confidence; measured values are simulated and scaled to a quarter).",
        "",
        "## Doing",
        "",
        "| item | weeks | value / quarter | source | confidence | depends on |",
        "|---|--:|--:|---|--:|---|",
    ]
    for it in p["chosen"]:
        lines.append(
            f"| {it['title']} | {it['effort']} | {eur(it['value'])} | {it['value_kind']} | {it['confidence']:.0%} | {', '.join(it.get('depends_on', [])) or '-'} |"
        )
    lines += ["", "## Not this quarter", "", "| item | weeks | value / quarter | why |", "|---|--:|--:|---|"]
    for it in p["deferred"]:
        lines.append(f"| {it['title']} | {it['effort']} | {eur(it['value'])} ({it['value_kind']}) | {it['why']} |")
    o = p["one_more_data_scientist"]
    adds = ", ".join(o["adds"]) or "nothing"
    lines += [
        "",
        f"**One more data scientist** ({o['capacity_weeks']} weeks) would add: {adds}, worth {eur(o['extra_expected_value'])} expected per quarter.",
        "",
    ]
    return "\n".join(lines)
