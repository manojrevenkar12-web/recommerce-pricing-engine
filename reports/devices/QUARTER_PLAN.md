# Data science plan, Q1 2027

Capacity: **29.1 data-scientist weeks** after support, reviews and run-the-business (config/team.yaml). Planned: 27 weeks, expected value **25,553 EUR** per quarter (value x confidence; measured values are simulated and scaled to a quarter).

## Doing

| item | weeks | value / quarter | source | confidence | depends on |
|---|--:|--:|---|--:|---|
| Move price A/B tests from grade level to device level (interference) | 2 | 5,000 EUR | estimate | 70% | - |
| Weekly pricing brief for Commercial (grounded, generated from decision logs) | 2 | 3,000 EUR | estimate | 90% | - |
| Global demand forecast replacing seasonal naive in replenishment reports | 4 | 6,000 EUR | estimate | 70% | - |
| Resale price forecast with the launch calendar (LightGBM, P10/P90) | 5 | 0 EUR | enabler | 70% | - |
| Price response from the test programme (censored Poisson, IV for the cover rule) | 4 | 0 EUR | enabler | 70% | - |
| Device pricing engine (launch-aware offers and prices), shadow mode, then category by category | 10 | 25,255 EUR | measured (simulated) | 60% | price-path, elasticity-iv |

## Not this quarter

| item | weeks | value / quarter | why |
|---|--:|--:|---|
| Feature tables in dbt/Snowflake shared by the pricing models | 5 | 4,000 EUR (estimate) | does not fit: 5 weeks, 2.1 left |
| Grade-level price spreads instead of one multiplier per device | 5 | 6,000 EUR (estimate) | does not fit: 5 weeks, 2.1 left |

**One more data scientist** (35.7 weeks) would add: dbt-features, grade-pricing, worth 3,900 EUR expected per quarter.
