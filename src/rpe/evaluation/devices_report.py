"""Reports for the electronics side, generated from reports/devices/*.json (never hand-edited):
EVALUATION.md, dashboard.html, the README block, QUARTER_PLAN.md and BRIEF.md."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from rpe.config import REPORTS, ROOT
from rpe.devices import brief as B
from rpe.devices import plan as P

OUT = REPORTS / "devices"
MODEL_NAMES = {
    "naive": "Last 4 weeks",
    "snaive": "Seasonal naive",
    "ets": "Damped trend (ETS)",
    "tsb": "TSB (intermittent)",
    "lgbm": "LightGBM, global",
}
POLICY_NAMES = {
    "rules": "Today's rules",
    "engine": "Engine",
    "engine_without_price_forecast": "Engine without price forecast",
    "engine_with_naive_elasticity": "Engine with naive elasticity",
}


def _load(kind: str) -> dict[str, Any] | None:
    p = OUT / f"{kind}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _pct(x: float, plus: bool = True) -> str:
    return f"{x * 100:+.1f}%" if plus else f"{x * 100:.1f}%"


def _eur(x: float) -> str:
    return f"{x:,.0f} EUR"


# ---------------------------------------------------------------------------------------------
def headline(sm: dict[str, Any]) -> dict[str, Any]:
    pol = sm["policies"]
    fd = sm["forecast_demand"]
    fp = sm["forecast_price"]["launch_inside"]
    pr = sm["price_response_error"]
    ab = sm["ab_design"]
    return {
        "value_vs_rules": pol["engine"]["vs_rules_pct"],
        "value_interval": pol["engine"]["vs_rules_pct_interval"],
        "underwater_rules": pol["rules"]["underwater_share"],
        "underwater_engine": pol["engine"]["underwater_share"],
        "pre_launch_rules": pol["rules"]["bought_in_4_weeks_before_launch"],
        "pre_launch_engine": pol["engine"]["bought_in_4_weeks_before_launch"],
        "launch_wape_snaive": fd["launch"]["snaive"]["wape"],
        "launch_wape_lgbm": fd["launch"]["lgbm"]["wape"],
        "launch_bias_ets": fd["launch"]["ets"]["bias"],
        "launch_bias_lgbm": fd["launch"]["lgbm"]["bias"],
        "normal_wape_snaive": fd["normal"]["snaive"]["wape"],
        "normal_wape_ets": fd["normal"]["ets"]["wape"],
        "normal_wape_lgbm": fd["normal"]["lgbm"]["wape"],
        "price_err_flat": fp["flat"],
        "price_err_lgbm": fp["lgbm"],
        "el_rand": pr["randomised_pooled"],
        "el_naive": pr["naive"],
        "el_dml": pr["dml"],
        "ab_true": ab["true_lift"],
        "ab_grade": ab["by_grade"]["mean_lift"],
        "ab_device": ab["by_device"]["mean_lift"],
        "ab_grade_bias": ab["by_grade"]["bias_rel"],
        "ab_device_bias": ab["by_device"]["bias_rel"],
        "ab_grade_cov": ab["by_grade"]["ci_coverage"],
        "ab_device_cov": ab["by_device"]["ci_coverage"],
    }


def readme_block(dev: dict[str, Any], held: dict[str, Any] | None) -> str:
    sm = dev["summary"]
    h = headline(sm)
    pol = sm["policies"]
    seeds = ", ".join(str(s) for s in sm["seeds"])
    lines = [
        f"Dev worlds {seeds}: 182 weeks of exported history under today's rules, then 26 weeks forward from the same market "
        "state for every policy (same buyers, sellers and prices), then a common 12-week wind-down. Scored against the simulator's truth.",
        "",
        "| | | |",
        "|---|---|---|",
        f"| **{h['value_vs_rules']:+.1f}%**<br>value vs today's rules<br><sub>interval over worlds {h['value_interval'][0]:+.1f}% to {h['value_interval'][1]:+.1f}%</sub> "
        f"| **{_pct(h['underwater_rules'], False)} → {_pct(h['underwater_engine'], False)}**<br>devices sold below what they cost<br><sub>sold for less, net of fees, than they cost</sub> "
        f"| **{h['launch_wape_snaive']:.2f} → {h['launch_wape_lgbm']:.2f}**<br>demand error (WAPE) in launch weeks<br><sub>seasonal naive → LightGBM</sub> |",
        f"| **{h['price_err_flat']:.3f} → {h['price_err_lgbm']:.3f}**<br>resale-price error when a successor launches<br><sub>mean abs. log error, flat → LightGBM</sub> "
        f"| **{_pct(h['el_naive'], False)} → {_pct(h['el_rand'], False)}**<br>error in price response<br><sub>naive regression → randomised tests</sub> "
        f"| **{h['ab_grade_bias']:+.0%} vs {h['ab_device_bias']:+.0%}**<br>A/B bias: test by grade vs by device<br><sub>grades of a device share buyers</sub> |",
        "",
        "| policy, 26 weeks + wind-down | value vs rules | bought | sold | sold below cost | bought in the 4 weeks before a launch |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for k, name in POLICY_NAMES.items():
        p = pol[k]
        lines.append(
            f"| {name} | {p['vs_rules_pct']:+.1f}% | {p['bought_26w']:,.0f} | {p['sold_26w']:,.0f} | {_pct(p['underwater_share'], False)} | {p['bought_in_4_weeks_before_launch']:,.0f} |"
        )
    if held:
        hs = held["summary"]
        hh = headline(hs)
        lines += [
            "",
            f"**Held-out worlds {', '.join(str(s) for s in hs['seeds'])}, run once** ([lock](reports/devices/heldout.lock)): "
            f"value vs rules {hh['value_vs_rules']:+.1f}% (interval {hh['value_interval'][0]:+.1f}% to {hh['value_interval'][1]:+.1f}%), "
            f"sold below cost {_pct(hh['underwater_rules'], False)} → {_pct(hh['underwater_engine'], False)}, launch-week demand error "
            f"{hh['launch_wape_snaive']:.2f} → {hh['launch_wape_lgbm']:.2f}, price-response error {_pct(hh['el_rand'], False)} (naive {_pct(hh['el_naive'], False)}), "
            f"A/B bias by grade {hh['ab_grade_bias']:+.0%} vs by device {hh['ab_device_bias']:+.0%}.",
        ]
    return "\n".join(lines)


def evaluation_md(dev: dict[str, Any], held: dict[str, Any] | None) -> str:
    sm = dev["summary"]
    out = [
        "# Electronics evaluation",
        "",
        f"Generated by `rpe devices report` from reports/devices/dev.json ({dev.get('generated', '')}). Do not edit.",
        "",
    ]
    out += ["## Headline", "", readme_block(dev, held), ""]
    out += [
        "## Demand forecast (rolling origin, last year of history, 1-8 weeks ahead)",
        "",
        "Scored on weeks that were not sold out. Launch weeks: two weeks before to eight weeks after the successor launched.",
        "",
        "| model | WAPE normal | WAPE launch | bias normal | bias launch | P10-P90 coverage normal | coverage launch |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    fd = sm["forecast_demand"]
    for m, name in MODEL_NAMES.items():
        out.append(
            f"| {name} | {fd['normal'][m]['wape']:.3f} | {fd['launch'][m]['wape']:.3f} | {fd['normal'][m]['bias']:+.3f} | {fd['launch'][m]['bias']:+.3f} | "
            f"{fd['normal'][m]['coverage_80']:.2f} | {fd['launch'][m]['coverage_80']:.2f} |"
        )
    imp = sm["forecast_demand_improvement_vs_snaive"]
    ime = sm["forecast_demand_improvement_vs_ets"]
    out += [
        "",
        "LightGBM's WAPE improvement, mean over worlds (pooled 95% lower bound; lowest single-world bound):",
        "",
        "| vs | normal weeks | launch weeks |",
        "|---|---|---|",
        f"| seasonal naive | {imp['normal']['mean']:+.1%} ({imp['normal']['pooled_lo']:+.1%}; {imp['normal']['min_lo']:+.1%}) | {imp['launch']['mean']:+.1%} ({imp['launch']['pooled_lo']:+.1%}; {imp['launch']['min_lo']:+.1%}) |",
        f"| damped-trend ETS | {ime['normal']['mean']:+.1%} ({ime['normal']['pooled_lo']:+.1%}; {ime['normal']['min_lo']:+.1%}) | {ime['launch']['mean']:+.1%} ({ime['launch']['pooled_lo']:+.1%}; {ime['launch']['min_lo']:+.1%}) |",
        "",
        f"Rows scored: {fd['normal']['rows']:,} normal, {fd['launch']['rows']:,} launch.",
        "",
    ]
    fp = sm["forecast_price"]
    out += [
        "## Resale price forecast",
        "",
        "Mean absolute log error of the price 2-8 weeks ahead against the true market price.",
        "",
        "| | flat (today's price) | category decay | LightGBM | P10-P90 coverage |",
        "|---|--:|--:|--:|--:|",
    ]
    for k, name in (("launch_inside", "a successor launches inside the horizon"), ("no_launch", "no launch inside")):
        out.append(f"| {name} | {fp[k]['flat']:.4f} | {fp[k]['decay']:.4f} | {fp[k]['lgbm']:.4f} | {fp[k]['coverage_80']:.2f} |")
    pr = sm["price_response_error"]
    out += [
        "",
        "## Price response",
        "",
        "Mean absolute relative error of the elasticity by category, against the truth.",
        "",
        "| method | error |",
        "|---|--:|",
        f"| randomised tests, censored Poisson + IV, pooled across categories (used by the engine) | {pr['randomised_pooled']:.1%} |",
        f"| same, not pooled | {pr['randomised_raw']:.1%} |",
        f"| naive regression on all other weeks | {pr['naive']:.1%} |",
        f"| double machine learning on all other weeks | {pr['dml']:.1%} |",
        "",
    ]
    out += ["Per world:", "", "| world | category | truth | randomised (pooled) | naive | DML |", "|---|---|--:|--:|--:|--:|"]
    for s in dev["per_seed"]:
        p = s["price_response"]
        for c, t in p["truth"].items():
            out.append(
                f"| {s['seed']} | {c} | {t:.2f} | {p['randomised']['pooled'][c]:.2f} | {p['naive']['raw'][c]:.2f} | {p['dml']['raw'][c]:.2f} |"
            )
    ab = sm["ab_design"]
    out += [
        "",
        "## Testing a price change: by grade or by device",
        "",
        f"A 5% price cut for six weeks. True effect of cutting every price: **{ab['true_lift']:+.1%} units**.",
        "",
        "| design | estimated lift (mean) | bias | 95% interval contains the truth | spread | spread with CUPED |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for d, name in (("by_grade", "randomised by grade (SKU)"), ("by_device", "randomised by device")):
        out.append(
            f"| {name} | {ab[d]['mean_lift']:+.1%} | {ab[d]['bias_rel']:+.0%} | {ab[d]['ci_coverage']:.0%} | {ab[d]['sd_lift']:.3f} | {ab[d]['sd_lift_cuped']:.3f} |"
        )
    out += [
        "",
        "Buyers switch between grades of the same device: a cheaper grade takes sales from its siblings in the control group, so a test by grade "
        "measures that switching on top of the real effect.",
        "",
        "## Policies",
        "",
        "| policy | value | vs rules | interval | cash in 26 weeks | wind-down cash | stock at 26 weeks | bought | sold | sold below cost | bought 4 weeks before a launch |",
        "|---|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for k, name in POLICY_NAMES.items():
        p = sm["policies"][k]
        iv = p["vs_rules_pct_interval"]
        out.append(
            f"| {name} | {_eur(p['value'])} | {p['vs_rules_pct']:+.1f}% | {iv[0]:+.1f}% to {iv[1]:+.1f}% | {_eur(p['cash_26w'])} | {_eur(p['wind_down_cash'])} | "
            f"{p['stock_at_26w']:,.0f} | {p['bought_26w']:,.0f} | {p['sold_26w']:,.0f} | {_pct(p['underwater_share'], False)} | {p['bought_in_4_weeks_before_launch']:,.0f} |"
        )
    g = sm["guardrails"]
    out += [
        "",
        f"Guardrails: {g['prices_checked']:,} engine prices and {g['offers_checked']:,} offers checked independently; "
        f"{g['price_outside'] + g['offer_outside']} outside their bounds.",
        "",
    ]
    from rpe.evaluation.devices import gate

    ok, lines = gate(sm)
    out += ["## Release gate (dev worlds)", "", "| check | value | result | why |", "|---|--:|---|---|"]
    for ln in lines:
        res = "pass" if ln["passed"] else ("**fail**" if ln["blocking"] else "tracked")
        out.append(f"| {ln['check']} | {ln['value']} | {res} | {ln['why']} |")
    out += ["", f"**{'PASSED' if ok else 'FAILED'}**", ""]
    if held:
        out += ["## Held-out worlds (run once)", "", readme_block(held, None), ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------
# dashboard: one static page, inline SVG, theme tokens, light and dark
CSS = """
:root{--surface-0:#f6f5f1;--surface-1:#ffffff;--ink:#191919;--ink-2:#5f5f5f;--ink-3:#8a8a8a;--rule:#e6e3dc;--grid:#efece6;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#6a4ce2;--good:#008a17;--bad:#ec4647;--r:10px;--gap:20px;--pad:22px;
--f-display:"Fraunces","Iowan Old Style",Georgia,serif;--f-body:"Inter",ui-sans-serif,system-ui,sans-serif;--f-mono:"JetBrains Mono",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root{--surface-0:#121212;--surface-1:#1b1b1b;--ink:#efefef;--ink-2:#b4b4b4;--ink-3:#8c8c8c;--rule:#2c2c2c;--grid:#262626;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#9887ef;--good:#0aac23;--bad:#eb6263}}
*{box-sizing:border-box}body{margin:0;background:var(--surface-0);color:var(--ink);font:14px/1.5 var(--f-body)}
main{max-width:1180px;margin:0 auto;padding:40px 28px 64px}
header{display:flex;justify-content:space-between;align-items:end;gap:var(--gap);border-bottom:1px solid var(--rule);padding-bottom:18px;margin-bottom:28px}
h1{font:600 34px/1.1 var(--f-display);letter-spacing:-.01em;margin:0}h1 em{font-style:italic;color:var(--s2)}
.sub{color:var(--ink-2);max-width:62ch;margin-top:8px}.meta{font:12px var(--f-mono);color:var(--ink-3);text-align:right}
.tiles{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin-bottom:var(--gap)}
.tile{background:var(--surface-1);border:1px solid var(--rule);border-radius:var(--r);padding:16px}
.tile b{display:block;font:600 24px/1.15 var(--f-display);font-variant-numeric:tabular-nums}.tile span{display:block;color:var(--ink-2);font-size:12px;margin-top:6px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:var(--gap)}
.card{background:var(--surface-1);border:1px solid var(--rule);border-radius:var(--r);padding:var(--pad)}
.card h2{font:600 16px/1.3 var(--f-body);margin:0 0 4px}.card p{color:var(--ink-2);margin:0 0 14px;font-size:13px}
.wide{grid-column:1 / -1}svg{display:block;width:100%;height:auto}svg text{fill:var(--ink-2);font:12px var(--f-body)}
svg .val{fill:var(--ink);font-variant-numeric:tabular-nums}svg .ax{stroke:var(--rule)}svg .gr{stroke:var(--grid)}
.legend{display:flex;gap:16px;font-size:12px;color:var(--ink-2);margin-top:8px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px 6px;border-bottom:1px solid var(--rule)}
th:first-child,td:first-child{text-align:left}th{color:var(--ink-3);font-weight:500}tr.hl td{font-weight:600}
footer{color:var(--ink-3);font-size:12px;margin-top:24px}
@media (max-width:900px){.tiles{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}}
@media (prefers-reduced-motion:no-preference){.card,.tile{animation:rise .5s cubic-bezier(.2,0,0,1) both}.card:nth-child(2){animation-delay:60ms}.card:nth-child(3){animation-delay:120ms}}
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
"""


def _bars(groups: list[str], series: list[tuple[str, str, list[float]]], fmt: str = "{:.2f}", w: int = 520, row: int = 30) -> str:
    """Horizontal grouped bars, value labels at the bar ends."""
    left, right = 150, 50
    n = len(series)
    h = len(groups) * (row * n + 14) + 10
    vmax = max(max(v) for _, _, v in series) * 1.08
    sx = lambda x: left + (w - left - right) * x / vmax  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    y = 6
    for gi, g in enumerate(groups):
        out.append(f'<text x="{left - 10}" y="{y + row * n / 2 + 4}" text-anchor="end">{html.escape(g)}</text>')
        for name, color, vals in series:
            v = vals[gi]
            out.append(
                f'<rect x="{left}" y="{y + 3}" width="{max(sx(v) - left, 1):.1f}" height="{row - 8}" rx="4" fill="var({color})"><title>{html.escape(name)}: {fmt.format(v)}</title></rect>'
            )
            out.append(f'<text class="val" x="{sx(v) + 6:.1f}" y="{y + row / 2 + 3}">{fmt.format(v)}</text>')
            y += row
        y += 14
    out.append(f'<line class="ax" x1="{left}" x2="{left}" y1="0" y2="{h}"/></svg>')
    return "".join(out)


def _dots(cats: list[str], truth: list[float], methods: list[tuple[str, str, list[float]]], w: int = 520) -> str:
    left, right, row = 110, 30, 34
    h = len(cats) * row + 30
    allv = truth + [x for _, _, v in methods for x in v]
    lo, hi = min(0.0, min(allv)) - 0.3, max(allv) + 0.5
    sx = lambda x: left + (w - left - right) * (x - lo) / (hi - lo)  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    for k in range(int(lo), int(hi) + 1):
        out.append(
            f'<line class="gr" x1="{sx(k):.1f}" x2="{sx(k):.1f}" y1="0" y2="{h - 22}"/><text x="{sx(k):.1f}" y="{h - 6}" text-anchor="middle">{k}</text>'
        )
    for i, c in enumerate(cats):
        y = 16 + i * row
        out.append(f'<text x="{left - 10}" y="{y + 4}" text-anchor="end">{html.escape(c)}</text>')
        out.append(
            f'<circle cx="{sx(truth[i]):.1f}" cy="{y}" r="8" fill="none" stroke="var(--ink)" stroke-width="2"><title>truth {truth[i]:.2f}</title></circle>'
        )
        for name, color, v in methods:
            out.append(
                f'<circle cx="{sx(v[i]):.1f}" cy="{y}" r="5" fill="var({color})" stroke="var(--surface-1)" stroke-width="2"><title>{name}: {v[i]:.2f}</title></circle>'
            )
    out.append("</svg>")
    return "".join(out)


def _path(ex: dict[str, Any], w: int = 1080, h: int = 260) -> str:
    left, right, top, bottom = 50, 20, 14, 30
    weeks = ex["weeks"]
    xs = lambda i: left + (w - left - right) * (i - weeks[0]) / (weeks[-1] - weeks[0])  # noqa: E731
    vals = [v for k in ("true", "q10", "q90", "flat", "p50") for v in ex[k] if v is not None]
    lo, hi = min(vals) * 0.98, max(vals) * 1.02
    ys = lambda v: top + (h - top - bottom) * (1 - (v - lo) / (hi - lo))  # noqa: E731
    out = [f'<svg viewBox="0 0 {w} {h}" role="img">']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        out.append(
            f'<line class="gr" x1="{left}" x2="{w - right}" y1="{ys(v):.1f}" y2="{ys(v):.1f}"/><text x="{left - 8}" y="{ys(v) + 4:.1f}" text-anchor="end">{v:.0f}</text>'
        )
    fw = [i for i, v in zip(weeks, ex["p50"], strict=True) if v is not None]
    band = [(xs(i), ys(v)) for i, v in zip(weeks, ex["q90"], strict=True) if v is not None] + [
        (xs(i), ys(v)) for i, v in reversed(list(zip(weeks, ex["q10"], strict=True))) if v is not None
    ]
    out.append('<polygon points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in band) + '" fill="var(--s1)" opacity=".15"/>')

    def line(key: str, color: str, dash: str = "", width: float = 2) -> str:
        pts = " ".join(f"{xs(i):.1f},{ys(v):.1f}" for i, v in zip(weeks, ex[key], strict=True) if v is not None)
        return f'<polyline points="{pts}" fill="none" stroke="var({color})" stroke-width="{width}" stroke-dasharray="{dash}" stroke-linejoin="round"/>'

    out.append(line("true", "--ink", "", 2))
    out.append(line("flat", "--s2", "5 4", 2))
    out.append(line("p50", "--s1", "", 2.5))
    xl = xs(ex["launch_week"])
    out.append(
        f'<line x1="{xl:.1f}" x2="{xl:.1f}" y1="{top}" y2="{h - bottom}" stroke="var(--ink-3)" stroke-dasharray="2 3"/>'
        f'<text x="{xl + 6:.1f}" y="{top + 12}">successor launches</text>'
    )
    xo = xs(ex["origin"])
    out.append(
        f'<line x1="{xo:.1f}" x2="{xo:.1f}" y1="{top}" y2="{h - bottom}" stroke="var(--ink-3)"/><text x="{xo - 6:.1f}" y="{top + 12}" text-anchor="end">forecast made</text>'
    )
    for i in weeks[:: max(1, len(weeks) // 8)]:
        out.append(f'<text x="{xs(i):.1f}" y="{h - 8}" text-anchor="middle">{i - ex["origin"]:+d}w</text>')
    if fw:
        out.append(f'<text class="val" x="{xs(fw[-1]) - 4:.1f}" y="{ys(ex["p50"][-1]) - 10:.1f}" text-anchor="end">LightGBM P50</text>')
    out.append("</svg>")
    return "".join(out)


def dashboard(dev: dict[str, Any], held: dict[str, Any] | None) -> str:
    sm = dev["summary"]
    h = headline(sm)
    fd = sm["forecast_demand"]
    models = list(MODEL_NAMES)
    s0 = dev["per_seed"][0]
    pr = s0["price_response"]
    cats = list(pr["truth"])
    tiles = [
        (f"{h['value_vs_rules']:+.1f}%", "value vs today's rules (dev worlds)"),
        (f"{_pct(h['underwater_rules'], False)} → {_pct(h['underwater_engine'], False)}", "devices sold below what they cost"),
        (f"{h['launch_wape_snaive']:.2f} → {h['launch_wape_lgbm']:.2f}", "demand error in launch weeks"),
        (f"{h['price_err_flat']:.3f} → {h['price_err_lgbm']:.3f}", "resale-price error around launches"),
        (f"{_pct(h['el_naive'], False)} → {_pct(h['el_rand'], False)}", "price-response error, naive → randomised"),
        (f"{h['ab_grade_bias']:+.0%} / {h['ab_device_bias']:+.0%}", "A/B bias, by grade / by device"),
    ]
    pol = sm["policies"]
    rows = "".join(
        f'<tr class="{"hl" if k == "engine" else ""}"><td>{name}</td><td>{pol[k]["vs_rules_pct"]:+.1f}%</td><td>{pol[k]["bought_26w"]:,.0f}</td><td>{pol[k]["sold_26w"]:,.0f}</td>'
        f"<td>{_pct(pol[k]['underwater_share'], False)}</td><td>{pol[k]['bought_in_4_weeks_before_launch']:,.0f}</td><td>{pol[k]['stock_at_26w']:,.0f}</td></tr>"
        for k, name in POLICY_NAMES.items()
    )
    ex = s0.get("price_example")
    path_card = (
        (
            f'<section class="card wide"><h2>{html.escape(ex["device"])}: resale price around its successor launch</h2>'
            "<p>True market price (black), a flat forecast (orange, dashed) and LightGBM with its P10-P90 band (blue), forecast four weeks before the launch.</p>"
            + _path(ex)
            + "</section>"
        )
        if ex
        else ""
    )
    held_note = ""
    if held:
        hh = headline(held["summary"])
        held_note = (
            f"<footer>Held-out worlds {', '.join(map(str, held['summary']['seeds']))}, run once: value vs rules {hh['value_vs_rules']:+.1f}%, "
            f"sold below cost {_pct(hh['underwater_rules'], False)} → {_pct(hh['underwater_engine'], False)}.</footer>"
        )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Device pricing: evaluation</title><style>{CSS}</style></head><body><main>
<header><div><h1>Buying devices <em>before</em> their price drops</h1>
<div class="sub">Forecasting, price response and buy offers for refurbished electronics, scored against a simulated market's hidden truth.
Generated by <code>rpe devices report</code>.</div></div>
<div class="meta">worlds {", ".join(map(str, sm["seeds"]))}<br>{dev.get("generated", "")}</div></header>
<div class="tiles">{"".join(f'<div class="tile"><b>{a}</b><span>{b}</span></div>' for a, b in tiles)}</div>
<div class="grid">
<section class="card"><h2>Demand forecast error (WAPE)</h2><p>Rolling origin over the last year, 1-8 weeks ahead. Lower is better.</p>
{_bars([MODEL_NAMES[m] for m in models], [("normal weeks", "--s1", [fd["normal"][m]["wape"] for m in models]), ("launch weeks", "--s2", [fd["launch"][m]["wape"] for m in models])])}
<div class="legend"><span><i style="background:var(--s1)"></i>normal weeks</span><span><i style="background:var(--s2)"></i>launch weeks</span></div></section>
<section class="card"><h2>Price response by category (world {s0["seed"]})</h2><p>Ring: the truth. Only the randomised tests land near it.</p>
{_dots(cats, [pr["truth"][c] for c in cats], [("randomised", "--s1", [pr["randomised"]["pooled"][c] for c in cats]), ("naive", "--s2", [pr["naive"]["raw"][c] for c in cats]), ("double ML", "--s3", [pr["dml"]["raw"][c] for c in cats])])}
<div class="legend"><span><i style="border:2px solid var(--ink);background:none"></i>truth</span><span><i style="background:var(--s1)"></i>randomised tests</span><span><i style="background:var(--s2)"></i>naive</span><span><i style="background:var(--s3)"></i>double ML</span></div></section>
{path_card}
<section class="card"><h2>A 5% price cut: what each test design reports</h2><p>True effect of cutting every price: {h["ab_true"]:+.1%} units. Interval contains the truth: by grade {h["ab_grade_cov"]:.0%}, by device {h["ab_device_cov"]:.0%}.</p>
{_bars(["true effect", "test by grade", "test by device"], [("lift", "--s1", [h["ab_true"] * 100, h["ab_grade"] * 100, h["ab_device"] * 100])], fmt="{:+.1f}%")}</section>
<section class="card"><h2>Policies: 26 weeks forward, then a common wind-down</h2><p>Same buyers, sellers and market for every policy.</p>
<table><thead><tr><th>policy</th><th>value vs rules</th><th>bought</th><th>sold</th><th>below cost</th><th>bought pre-launch</th><th>stock left</th></tr></thead><tbody>{rows}</tbody></table></section>
</div>{held_note}</main></body></html>"""


# ---------------------------------------------------------------------------------------------
def write_plan() -> str:
    dev = _load("dev")
    measured = dev["summary"]["measured_eur_26w"] if dev else {}
    p = P.plan(measured)
    md = P.markdown(p)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "QUARTER_PLAN.md").write_text(md)
    return md


def write_brief() -> tuple[str, str]:
    lg = json.loads((OUT / "engine_log_dev.json").read_text())
    log = pd.DataFrame(lg["rows"])
    week = B.pick_week(log)
    f = B.facts(log, week)
    text, source = B.with_claude(f)
    (OUT / "BRIEF.md").write_text(text + f"\n\n<sub>World {lg['seed']}, engine decision log; written by: {source}.</sub>\n")
    return text, source


def write_all() -> list[Path]:
    dev = _load("dev")
    if dev is None:
        raise SystemExit("run `rpe devices dev` first")
    held = _load("heldout")
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    (OUT / "EVALUATION.md").write_text(evaluation_md(dev, held))
    paths.append(OUT / "EVALUATION.md")
    (OUT / "dashboard.html").write_text(dashboard(dev, held))
    paths.append(OUT / "dashboard.html")
    write_plan()
    paths.append(OUT / "QUARTER_PLAN.md")
    write_brief()
    paths.append(OUT / "BRIEF.md")
    readme = ROOT / "README.md"
    text = readme.read_text()
    block = readme_block(dev, held)
    if "<!-- devices:start -->" in text:
        text = re.sub(
            r"<!-- devices:start -->.*?<!-- devices:end -->",
            lambda _: f"<!-- devices:start -->\n{block}\n<!-- devices:end -->",
            text,
            flags=re.S,
        )
        readme.write_text(text)
        paths.append(readme)
    return paths
