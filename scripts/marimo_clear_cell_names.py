#!/usr/bin/env python
"""Clear the cell names of a live marimo notebook.

Cell names are how a person and an agent refer to the same cell: marimo shows
the name in the cell header, so "the cell named cloud_distances" points at one
place for both of them, where a cell id points at one place for only one of
them.  A named code cell also reads as a labeled step, so the names usually
stay.

This is for the times they should not: a notebook being published as a figure,
or one where a naming pass went wrong and the simplest repair is to start over.

This runs inside a marimo kernel, not as a standalone program.  It uses
``marimo._code_mode``, which is a private agent API available only in the
scratchpad of a running notebook.  Pass the file to the pairing helper:

    bash scripts/execute-code.sh --url http://127.0.0.1:2718 \
        scripts/marimo_clear_cell_names.py

A cell named ``setup`` keeps its name.  That name is structural: marimo runs a
setup cell before every other cell, so removing it changes when the cell runs.

Nothing else about the notebook changes.  Clearing a name does not touch the
code, the outputs, or the dataflow.
"""
import marimo._code_mode as cm

#: marimo stores an unnamed cell with this name.
UNNAMED = "_"

#: Names that carry behavior and must survive a clear.
STRUCTURAL = {"setup"}


async def clear_cell_names():
    """Reset every cell name to unnamed, and report what changed."""
    async with cm.get_context() as ctx:
        cleared, kept = [], []
        for cell in ctx.cells:
            name = cell.name
            if not name or name == UNNAMED:
                continue
            if name in STRUCTURAL:
                kept.append(name)
                continue
            ctx.edit_cell(cell.id, name=UNNAMED)
            cleared.append(name)

    if cleared:
        print(f"cleared {len(cleared)} cell name(s): {', '.join(sorted(cleared))}")
    else:
        print("no cell names to clear")
    if kept:
        print(f"kept {len(kept)} structural name(s): {', '.join(sorted(kept))}")


await clear_cell_names()
