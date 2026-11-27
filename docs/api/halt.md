# Halt Rule

The QD-score halt rule, which the survey driver runs by default. The driver
records one row `(S, N, m)` per checkpoint: the sum and the count of the elite
log-likelihoods, and their running minimum. The functions here read those
rows. `qd_scores` gives the QD-score of each checkpoint under one offset.
`growth_exponent` gives the exponent `beta` against the half checkpoint.
`past_guard` applies the guard, and `qd_halts` applies the whole rule: the
growth exponent must be at or below `qd_tau` at a checkpoint and at its half
checkpoint. `persist=False` judges the reading at the checkpoint alone, which
an analysis can use to see what the second condition changes. The driver
always applies both conditions.

When a budget ends before the halt, `budget_message` gives the text of the
warning. It calls `fit_models` and `variations_to_tau` for the three
accumulation functions in `MODELS`.
[Section 6 of the theory overview](../theory/index.md#6-stopping-rules-for-a-survey)
gives the theory of the rule, and
[Stopping a Survey: Settings and Trade-offs](../theory/halt.md) gives the
guidance for using it.

The constants of the rule are in `hifuku.constants`: `HALT_QD_TAU`, the
default of `qd_tau`; `HALT_QD_GUARD_DOUBLINGS`, the guard; and
`HALT_QD_MIN_CHECKPOINTS`, the fewest checkpoints the automatic cadence leaves
in a budget.

::: hifuku.halt
