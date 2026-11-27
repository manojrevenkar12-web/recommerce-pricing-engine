# Repeatable tasks

| task | how | done when |
|---|---|---|
| Rebuild the media side | `rpe run --workers 4` | `rpe gate` passes; `reports/EVALUATION.md` regenerated |
| Rerun the electronics dev worlds | `rpe devices dev`, then `rpe devices report` | `rpe devices gate` passes; README block, dashboard, plan and brief regenerated |
| Add a device forecast model | add it to `src/rpe/devices/forecast.py` and `MODELS`; it is scored in the same rolling-origin backtest | it appears in `reports/devices/EVALUATION.md`; the champion is chosen by the gate, not by hand |
| Change a business setting | edit `config/devices_pricing.yaml` (guardrails, rules, test programme) | the dev worlds rerun and the gate still passes |
| Plan the next quarter | edit `config/team.yaml` (capacity, backlog, estimates), `rpe devices plan` | `reports/devices/QUARTER_PLAN.md` says what is in, what is out and why |
| Write the Commercial brief | `rpe devices brief` (set `ANTHROPIC_API_KEY` for a Claude rewrite) | every number in the brief passes the grounding check, or the template is used |
| Held-out worlds | `rpe devices heldout` once; `rpe devices check` afterwards | the lock matches; never rerun to improve a number (`--force --reason` records why) |
