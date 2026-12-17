# Run Parameters

Every value that controls a survey is a field of one of these two classes, one
key of the plan file, and one command-line flag. The command-line surface is
generated from `dataclasses.fields()`, so a new field reaches all three places.

`ArchiveParams` holds the values with the same meaning on every backend.
`GpuParams` holds the values only a device backend can use. The two stay
separate so that a device value on a host run is an error and not a setting with
no effect.

A caller gives ordered override layers to `resolve`: the backend capability
defaults, then the plan file, then the command-line flags. A later layer wins.

## Halt parameters

`halt_rule` selects the rule that halts a survey. Each other halt parameter
belongs to one rule.

| Parameter | Rule | Default |
| - | - | - |
| `halt_rule` | both | `"qd_score"`; the other value is `"rate"` |
| `qd_tau` | QD-score | `HALT_QD_TAU` = 0.25 |
| `rate_window` | rate | `HALT_RATE_WINDOW` = 10 checkpoints |
| `rate_coverage_eps` | rate | `HALT_RATE_COVERAGE_EPS` = 2.0e-4 |
| `rate_precision_eps` | rate | `HALT_RATE_PRECISION_EPS` = 1.0e-4 |

`halt` and `force_full_run` have the same meaning under both rules.
`qd_tau` must lie between 0 and 1, exclusive. A parameter of the rule not in
use must keep its default value. Otherwise validation raises `ValueError`, and
the message names the rule in use. The guard of the QD-score rule is the
constant `HALT_QD_GUARD_DOUBLINGS`, not a parameter.

When `checkpoint_every` is `auto` and a halt is asked for, `fitted` caps the
cadence so that the budget holds enough checkpoints for the rule. Under the
QD-score rule the cap is `n_iters // HALT_QD_MIN_CHECKPOINTS`. Under the rate
rule it is `n_iters // rate_window`.

## Parameters of a stored record

The task digest of a record hashes the fields named in `DIGESTED_FIELDS`, with
their stored values. A test holds `DIGESTED_FIELDS` equal to
`digested_fields(ArchiveParams)`, so a field added without a schema step stops
the suite. Five fields are not digested. `n_walkers`, `walk_steps` and
`checkpoint_every` are set by each backend from its capabilities. `n_iters`
and `qd_tau` set how long a survey runs, and the record holds their effect as
outcomes: the variations made, and beta at each checkpoint. Since digest
scheme 4, a survey carried on with another budget or tau asks the same
question.

`ArchiveParams.from_record` rebuilds the parameters of a stored record.
Verification and replay both rebuild parameters through it. A record of schema
15 written before 2026-11-25 stores two fields that no parameter set has any
more, `legacy_qd_halt` in its parameters and `legacy_binning` in its device
parameters, both as False. `stored_fields` leaves them out of a copy and does
not change the stored mapping, so the seal of the record still holds. A
retired field set to any other value is refused.

## Classes

::: hifuku.params.ArchiveParams

::: hifuku.params.GpuParams
