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

**Plain technical prose in documentation, docstrings, and comments.** The audience
is academic. Use precise technical language. Do not use buzzwords (for example
on-ramp, deliverable, leverage). Do not use a metaphor unless it is standard in
phylogenetics or in metadynamics and numerical methods (likelihood landscape is
standard). This rule governs written artifacts, not conversation.

**No construction-scaffolding names in finished code.** Prefer names descriptive of
function. Phase numbers, step IDs, and similar build-process labels (for example
`phase8`, `Step B2`) may be used temporarily as wayfinding while a construction phase
is in progress, but remove them from code, comments, docstrings, and filenames before
that phase reaches its green gate. Phase and step IDs belong permanently only in the
plan, the ledger (`CHECKPOINT.md`), and the decision log (`DECISIONS.md`).

## Citations

References are added by running `scripts/build_refs.sh`, never by editing
`references/refs.bib` by hand. Never invent a citation; if a needed key is
missing, stop and ask the human to add the DOI to `build_refs.sh`.

## Literature and mathematical reasoning

Consult the source PDFs in `docs/theory/literature/` before composing any
mathematical concept in code or prose. Read the source; do not rely on memory.

Assume your algebraic reasoning may be wrong. Before you commit math to code or
prose, verify it with a SymPy script saved in `docs/theory/algebra/`, named by the
bibtex key or keys of the source paper plus a short concept name (for example
`docs/theory/algebra/berger1989amr-mesh.py`).

## Controlled writing

Use the `ste-writing` skill in strict mode when you compose docstrings, commit
messages, changelog entries, and decision-log (`DECISIONS.md`) entries.

## Invariants

See `CONSTRAINTS.md` for the full hard-constraint list. Key ones:

- float32 partials + per-node rescaling; never float64 partials.
- numba.cuda only; no other GPU backend.
- `env.lock` is sacred; never upgrade or regenerate it without explicit instruction.
- Never create a git tag with a red or skipped test suite.
- Prior art queried via graphify only; never grep or whole-file reads of `prior_art/`.
