# Hifuku: Project Rules for Claude

## Style

**American English throughout.** Use American spellings in all code, comments,
docstrings, and documentation. Common pairs: optimize/optimise,
normalize/normalise, initialize/initialise, behavior/behaviour, center/centre,
parameterize/parameterise.

**No em-dashes (—) in prose you write.** The only exception is when directly
quoting a source that uses one. In running sentences use a comma, semicolon, or
colon as the grammar demands. Structural use of a hyphen ( - ) as a
name-description separator in list items or section headers is acceptable.

## Citations

References are added by running `scripts/build_refs.sh`, never by editing
`references/refs.bib` by hand. Never invent a citation; if a needed key is
missing, stop and ask the human to add the DOI to `build_refs.sh`.

## Invariants

See `CONSTRAINTS.md` for the full hard-constraint list. Key ones:

- float32 partials + per-node rescaling; never float64 partials.
- numba.cuda only; no other GPU backend.
- `env.lock` is sacred; never upgrade or regenerate it without explicit instruction.
- Never create a git tag with a red or skipped test suite.
- Prior art queried via graphify only; never grep or whole-file reads of `prior_art/`.
