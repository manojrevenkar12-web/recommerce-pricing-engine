# 0006: Device buy offers are tied to the resale price at the time of sale

## Context

A used phone loses value every week and drops 8-12% in the three weeks after its successor
launches, which is also when most owners trade theirs in. Today's rule pays a fixed share of our
*current* sell price, so it pays the most for devices in the weeks just before their price falls,
and sells a share of them below what they cost.

## Decision

The device engine plans 12 weeks per device every week and applies the first:

- the resale price path comes from a LightGBM forecast of the log price ratio with the announced
  successor launch as a feature (P50 and P10);
- sales at each candidate price come from the demand forecast and the randomised price response
  (ADR 0007), and expected sales are E[min(demand, stock)], so a lean shelf is not mistaken for a
  free one;
- one sell multiplier (vs the lowest competitor) for all grades of a device, so grades do not
  undercut each other, and one offer multiplier (vs the buy-back quote), or no buying;
- buying stops when the pessimistic (P10) resale at the expected sale time no longer covers the offer
  and refurbishment, or when cover exceeds the limit (config/devices_pricing.yaml).

Policies are scored over 26 weeks and then a common 12-week wind-down (no buying, rule prices, the
same buyers), with what is left sold in bulk. Stock at the end is not counted at its full market
price: for devices, the time it takes to sell is where the value goes.

## Consequences

- Fewer devices sold below cost and fewer bought in the four weeks before a launch (EVALUATION.md).
- The engine buys and sells fewer devices than the rules at a higher margin. Whether that is the
  right volume is a business choice (market share vs margin) that the volume guardrail can express.
- The announced launch date is a feature: if launches are announced later than three weeks ahead,
  the gain shrinks (measured by the ablation without the price forecast).
