# 0007: Device price tests are randomised by device, and read with a censored model

## Context

Buyers switch between grades of the same device. A price test randomised by grade (SKU) lets a
cheaper grade take sales from its sibling in the control group, and the test then reports the
switching on top of the real effect. Two more problems sit in the history: sold-out weeks hide the
weeks in which a price cut worked, and today's cover rule raises the price again after a cut brings
extra sales.

## Decision

- Price-test cells are assigned by device (all grades together), four weeks at a time, by a hash of
  the device and the cell (src/rpe/devices/rules.py).
- Price response is estimated only from test-cell weeks (as in ADR 0003), by Poisson regression per
  device and grade with device, week and grade effects; a sold-out week contributes "demand was at
  least the stock" (censored likelihood).
- The response to the multiplier is divided by how much of it reached the shelf price (the first
  stage), which is the instrumental-variables estimate of the response to the price actually charged.
- Categories are pooled towards each other by empirical Bayes.

## Consequences

- The recovered response is close to the truth; a naive regression on the other weeks and double
  machine learning are not, because nearly all of their price variation comes from the cover rule.
- The test programme costs margin (25% of devices in cells of +-10%); its value is measured by the
  ablation that runs the engine on the naive estimate instead.
