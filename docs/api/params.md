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

`converge` and `force_full_run` have the same meaning under both rules.
`qd_tau` must lie between 0 and 1, exclusive. A parameter of the rule not in
use must keep its default value. Otherwise validation raises `ValueError`, and
the message names the rule in use. The guard of the QD-score rule is the
constant `HALT_QD_GUARD_DOUBLINGS`, not a parameter.

When `checkpoint_every` is `auto` and a halt is asked for, `fitted` caps the
cadence so that the budget holds enough checkpoints for the rule. Under the
QD-score rule the cap is `n_iters // HALT_QD_MIN_CHECKPOINTS`. Under the rate
rule it is `n_iters // rate_window`.

## Parameters of a stored record

The task digest of a record hashes the digested fields of the record's own
schema, with their stored values. `DIGESTED_FIELDS_V12` holds the names for
schema 12 and earlier, and `DIGESTED_FIELDS_V13` holds the names for schema 13.
Thus a record hashes as it did when it was sealed. A test holds
`DIGESTED_FIELDS_V13` equal to `digested_fields(ArchiveParams)`.

`ArchiveParams.from_record` rebuilds the parameters of a stored record. A
record of schema 12 or earlier names no halt rule and is read under the rate
rule. It stores the rate-rule settings as `coverage_eps`, `precision_eps` and
`gate_window`, which are read as `rate_coverage_eps`, `rate_precision_eps` and
`rate_window`. Verification and replay both rebuild parameters through
`from_record`.

## Classes

::: hifuku.params.ArchiveParams

::: hifuku.params.GpuParams
