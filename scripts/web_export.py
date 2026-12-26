"""Write the browser application's data and the JavaScript test fixtures.

``make export`` runs this script when a file under ``src/hifuku``, this
script or an exported study's alignments is newer than its last run.  The
targets ``docs``, ``serve``, ``test-web`` and ``smoke`` run ``export`` first.

    python scripts/web_export.py

writes ``docs/app/data/`` and ``web/fixtures/``.  ``docs/app/data/`` holds
the page's data:

- the alignment files of each example dataset, copied byte for byte from
  the study, in ``examples/<key>/``, and the manifest
  ``examples/index.json``, which gives the name and the files of each
  example (:func:`write_examples`);
- one kernel file for each arithmetic variant, which serves every dataset;
- the defaults that the page uses to build a framework;
- the probe, profile and benchmark files.

The page opens an example as it opens the files of a reader.  The page
makes everything else from the alignments: the trees, the chart, each
gene's task and its digest, and the setup on the device.
``web/fixtures/`` holds what Python made from the same data, which the
JavaScript tests compare with.  ``web/fixtures/frameworks/`` holds the
framework file of each dataset under the branch score metric, and the
framework file of each quartet framework (:data:`QUARTET_FRAMEWORKS`).  A
framework file holds the FASTA text of each alignment, the chart's
anchors, the run's parameters and the constants.  A quartet framework file
also holds the constants of the quartet metric and the size N_g of the
placement sample of each gene.  For each task, the fixtures hold the task
itself and its recorded setup: every buffer allocation, write and kernel
run of ``DeviceBackend.prepare`` and ``seed``, recorded with
:func:`hifuku.wgsl.resident.recording`.  ``quartet.json`` holds the
setups, the anchor distances on the placement taxa of each gene, the anchor
distances of the chart search and one pass
of the quartet framework.  ``quartet_build.json`` holds the quartet framework
build of the same alignments (:func:`quartet_build_record`): k_F, the
assessment of every anchor pair, the chosen charts, the misfits, N_g, the
bound on two float64 readings of each value and the margin of each decision.
Everything comes from the Python code of this checkout, run on this
machine's WebGPU device and sized to the WebGPU default limits.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import math
import re
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
#: dataset -> (alignment folder, file pattern, substitution model)
DATASETS = {
    "synthetic_2d": (ROOT / "studies" / "synthetic-2d" / "results_alignments"
                     / "20261211T083210Z", "gene*.fasta", "auto"),
    "ncldv_markers": (ROOT / "studies" / "ncldv-markers" / "results_core"
                      / "20261211T084338Z", "*.faa", "auto"),
}
#: The name that the page shows for each example dataset.
EXAMPLE_NAMES = {
    "synthetic_2d": "Three simulated genes (8 taxa)",
    "ncldv_markers": "Ten Nucleocytoviricota marker genes (49 taxa)",
}
#: The framework fixtures with the quartet metric: fixture -> the dataset
#: whose alignments it reads.  Each is the framework that ``hifuku run
#: --metric quartet`` chooses for the dataset.  The JavaScript tests compare
#: the page's quartet framework with it.
QUARTET_FRAMEWORKS = {"ncldv_markers_quartet": "ncldv_markers"}
#: The survey seed of every exported task.
SEED = 0
#: The roles whose kernels use the float-float arithmetic.
ARITHMETIC_ROLES = frozenset({"stage.moves", "stage.matrices", "stage.product",
                              "stage.placement", "stage.quartet_placement",
                              "archive.write_winners"})


def _b64(words) -> str:
    data = np.ascontiguousarray(words).view(np.uint32).astype("<u4")
    return base64.b64encode(data.tobytes()).decode()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _release() -> str:
    """The release part of the installed version (scripts/export_key.py,
    release_of).  The CI cache of the export is keyed on this part, so the
    export embeds no more of the version than this."""
    import importlib.util
    from hifuku.walker_probe import _version
    spec = importlib.util.spec_from_file_location("hifuku_export_key",
                                                  ROOT / "scripts" / "export_key.py")
    export_key = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_key)
    return export_key.release_of(_version())


def _finite(x):
    """A float for JSON, with NaN and the infinities written as None."""
    x = float(x)
    return x if math.isfinite(x) else None


def _dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n")


def _variant_name(a) -> str:
    return f"{a.two_sum}-{a.two_prod}"


def _rng_state(generator) -> dict:
    s = generator.bit_generator.state
    return {"state": str(s["state"]["state"]), "inc": str(s["state"]["inc"]),
            "has_uint32": int(s["has_uint32"]), "uinteger": int(s["uinteger"])}


# -- the arithmetic self-test ------------------------------------------------

def _b64_array(values, dtype) -> str:
    """``values`` as little-endian ``dtype`` bytes, in base64."""
    data = np.ascontiguousarray(values, dtype=np.dtype(dtype).newbyteorder("<"))
    return base64.b64encode(data.tobytes()).decode()


def probe() -> dict:
    """The inputs and answers of the checks ``choose_arithmetic`` runs, for
    the browser's ``chooseArithmetic``.

    The rounding probe; the fma probe; and for each variant, its error-free
    check, which compares the device's TwoSum and TwoProduct with their exact
    results (:func:`hifuku.wgsl.device.error_free_expected`), and its product
    check on the broad and the sharp input of the self-test.
    """
    from hifuku.constants import WGSL_RUNTIME_GROUP, WGSL_WORKGROUP_SIZE
    from hifuku.precision import weighted_product_log_error
    from hifuku.wgsl import device, likelihood
    from hifuku.wgsl.arithmetic import ARITHMETICS, Arithmetic, wgsl_source

    ulp = 2.0 ** -23
    addends = np.array([1.0, 0.75 * ulp, 1.0, 0.25 * ulp,
                        -1.0, -0.75 * ulp, -1.0, -0.25 * ulp], dtype=np.float32)
    expected = np.array([1.0 + ulp, 1.0, -(1.0 + ulp), -1.0], dtype=np.float32)
    inputs = []
    for name, (sites, weights) in zip(("broad", "sharp"), likelihood._self_test_inputs()):
        norm = likelihood.normalized_sites(sites)
        magnitudes = np.abs(np.log(norm[:, 0].astype(np.float64))
                            + norm[:, 1].astype(np.float64) * math.log(2.0))
        inputs.append({
            "name": name,
            "sites": [[float(h), float(e)] for h, e in norm.astype(np.float32)],
            "weights": [int(w) for w in np.asarray(weights, np.uint32)],
            "want": float(likelihood.host_log_product(sites, weights)),
            "bound": float(weighted_product_log_error(weights, magnitudes,
                                                      WGSL_WORKGROUP_SIZE))})
    exact = device.error_free_expected()
    pairs = {k: _b64_array(v, np.float32) for k, v in exact.items()}
    variants = []
    for a in ARITHMETICS:
        product = likelihood.product_kernel_source(wgsl_source(a))
        error_free = wgsl_source(a) + device._ERROR_FREE_PROBE
        variants.append({
            "name": _variant_name(a), "two_sum": a.two_sum, "two_prod": a.two_prod,
            "needs_runtime": bool(a.needs_runtime),
            "needs_fused_fma": bool(a.needs_fused_fma),
            "error_free_source": error_free, "error_free_sha256": _sha(error_free),
            "product_source": product, "sha256": _sha(product)})
    rounding = wgsl_source(Arithmetic("int", "split")) + device._ROUNDING_PROBE
    fma = wgsl_source(Arithmetic("int", "split")) + device._FMA_PROBE
    factor = float(np.float32(1.0 + 2.0 ** -12))
    return {"schema": 2, "runtime_group": WGSL_RUNTIME_GROUP,
            "workgroup_size": WGSL_WORKGROUP_SIZE,
            "rounding": {"source": rounding, "sha256": _sha(rounding),
                         "addends": [float(x) for x in addends],
                         "expected_words": [int(w) for w in expected.view(np.uint32)]},
            "fma": {"source": fma, "sha256": _sha(fma), "factors": [factor, factor]},
            "error_free": {"count": int(len(exact["a"])), **pairs},
            "inputs": inputs,
            "variants": variants}


def profile_probes() -> dict:
    """The probes of :mod:`hifuku.wgsl.profile`, for the browser benchmark,
    which runs them on its own device and checks them as ``check`` does."""
    from hifuku.wgsl import profile
    probes = []
    for p in profile.behavior_probes() + profile.rule_probes():
        x, y, z = p.inputs()
        entry = {"name": p.name, "kind": p.kind, "rule": p.rule, "out": p.out,
                 "source": p.source, "sha256": _sha(p.source), "count": int(len(x)),
                 "x": _b64_array(x, np.float32), "y": _b64_array(y, np.float32),
                 "z": _b64_array(z, np.float32)}
        if p.kind == "rule":
            entry.update({k: _b64_array(getattr(p, k), np.float64)
                          for k in ("exact", "lo", "hi")})
        else:
            entry["outcomes"] = p.outcomes
        probes.append(entry)
    return {"schema": 1, "probes": probes}


def bench_kernels() -> dict:
    """The calibration workloads of ``scripts/bench.py`` at size ``small``,
    for the browser benchmark: the kernels and the sizes."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("hifuku_bench_for_export",
                                                  ROOT / "scripts" / "bench.py")
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    spec.loader.exec_module(bench)
    from hifuku.constants import WGSL_WORKGROUP_SIZE
    copy, fma, empty = bench._wgsl_kernels()
    words, invocations = bench._CALIBRATION["small"]
    indices = np.unique(np.linspace(0, invocations - 1, 257).astype(np.int64))
    return {"schema": bench.SCHEMA, "size": "small", "workgroup_size": WGSL_WORKGROUP_SIZE,
            "commit": bench._git_commit(), "dirty": bench._git_dirty(),
            "app_survey": {"example": "synthetic_2d", "gene": APP_GENE},
            "target_seconds": bench._CALIBRATION_SECONDS["small"],
            "max_dispatches": bench._CALIBRATION_DISPATCHES,
            "copy": {"source": copy, "sha256": _sha(copy), "words": words},
            "fma": {"source": fma, "sha256": _sha(fma), "invocations": invocations,
                    "loop": bench._FMA_LOOP,
                    # The host's results at a sample of invocations, which the
                    # browser compares with the device's (bench.fma_check_reason).
                    "check": {"indices": [int(i) for i in indices],
                              "expected": [float(x) for x in bench.fma_expected(indices)],
                              "tolerance": bench.FMA_TOLERANCE}},
            "submission": {"source": empty, "sha256": _sha(empty)}}


# -- frameworks and prepared surveys -------------------------------------------

def framework_for(dataset: str, metric: str):
    """The framework, spec and batch that ``hifuku run`` chooses for the
    dataset, with the tree metric ``metric``."""
    from hifuku.cli import _labels_for, _select_charts, build_parser
    from hifuku.framework import Framework

    folder, pattern, model = DATASETS[dataset]
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no alignments match {folder / pattern}")
    labels = _labels_for(paths, "stems")
    args = build_parser().parse_args(["run", *map(str, paths), "unused.h5",
                                      "--model", model, "--metric", metric])
    choice = _select_charts(args, paths, labels)
    return (Framework.build(choice.spec), choice.spec, choice.batch)


def _roles(handle) -> dict:
    from hifuku.wgsl import resident
    roles = {f"archive.{k}": v for k, v in handle.archive._sources.items()}
    roles.update({f"stage.{k}": v for k, v in handle.walk._stage.items()})
    if handle.walk.n_quartets:
        # The quartet placement has other bindings and constants than the
        # branch-score placement, so the kernel files hold it as its own role.
        roles["stage.quartet_placement"] = roles.pop("stage.placement")
    roles.update({f"walk.{k}": v for k, v in handle.walk._glue.items()})
    roles["resident.fill"] = resident._FILL
    return roles


def exported_roles(roles: dict, placement) -> dict:
    """The kernels that go to the kernel file for one task: its ``roles``,
    and, for a quartet task (``placement`` is not None), the pair kernel of
    the placement's metric under :data:`PAIR_ROLE`.  The pair kernel is no
    part of a task's setup, so it is not in ``roles``."""
    from hifuku.wgsl.pairs import pairs_source
    exported = dict(roles)
    if placement is not None:
        exported[PAIR_ROLE] = pairs_source(placement.triangle.tree_metric, placement.n)
    return exported


def _ops(log, role_of: dict, needs_runtime: bool) -> list:
    """The recorded operations as setup ops, with each kernel named by role."""
    ops = []
    for entry in log:
        if entry[0] == "alloc":
            ops.append({"op": "alloc", "name": entry[1], "words": int(entry[2])})
        elif entry[0] == "write":
            words = np.asarray(entry[3], dtype=np.uint32)
            if words.size > 1 and (words == words[0]).all():
                # A constant write, such as the empty fitness of every pool
                # slot, is one word and a count.
                ops.append({"op": "fill", "name": entry[1], "offset": int(entry[2]),
                            "count": int(words.size), "word": int(words[0])})
            else:
                ops.append({"op": "write", "name": entry[1], "offset": int(entry[2]),
                            "data": _b64(words)})
        else:
            steps = []
            for code, groups, bindings, runtime, _name in entry[1]:
                role = role_of.get(code)
                if role is None:
                    raise RuntimeError("a recorded kernel has no role")
                uses = role in ARITHMETIC_ROLES
                if runtime != (uses and needs_runtime):
                    raise RuntimeError(f"{role}: the recorded runtime binding does "
                                       f"not follow from its role")
                steps.append({
                    "role": role,
                    "workgroups": list(groups) if isinstance(groups, tuple) else int(groups),
                    "bindings": [b if isinstance(b, str) else {"data": _b64(b)}
                                 for b in bindings],
                    "arithmetic": uses})
            ops.append({"op": "run", "steps": steps})
    return ops


def _fitted(ctx, params):
    """The parameters sized as WgslBackend.fit sizes them, without its probe
    of the device's memory: the walker count is the largest whose buffers fit
    one storage binding and one dispatch dimension, at most ARCHIVE_WALK_M.
    The probe halves the count on a device that runs out of memory, which
    would make the export depend on the machine that runs it; the browser's
    default limits alone decide it here."""
    from hifuku.constants import ARCHIVE_WALK_M
    from hifuku.wgsl.backend import _walker_bytes
    from hifuku.wgsl.device import storage_limit, workgroup_limit

    if not params.needs_fitting:
        return params
    per_walker = max(_walker_bytes(ctx, params.walk_steps).values())
    walkers = min(ARCHIVE_WALK_M, workgroup_limit(), storage_limit() // per_walker)
    if walkers < 1:
        raise ValueError(f"one walker needs {per_walker} bytes in one binding, and the "
                         f"browser's bindings hold {storage_limit()}")
    return params.fitted(int(walkers))


def layout_names() -> list:
    """The constants of a kernel's header that depend on the walker count:
    the offsets of the candidate buffer's fields, which scale with its slots,
    and of the pool's fields, which scale with its capacity, with the
    capacity itself."""
    from hifuku.wgsl.archive import _CAND_FIELDS, _POOL_FIELDS
    return ([name for name, _ in _CAND_FIELDS] + [name for name, _ in _POOL_FIELDS]
            + ["CAP", "W_INDEX"])


def layout_values(archive) -> dict:
    """The values of :func:`layout_names` for one archive."""
    return {**archive._cand, **archive._pool, "CAP": int(archive.capacity),
            "W_INDEX": int(archive.capacity)}


def _indexed(*names: str, count: int) -> list:
    return [f"{name}{k}" for name in names for k in range(count)]


#: The constants of each kernel's header that a task or a run sets, by role:
#: the sizes, the strides, the offsets of the packed buffers, the move mix
#: and the chart's placement constants.  A role of the archive or of the
#: walk's glue takes the names of its group.  The page computes each of them
#: (docs/app/gpu/constants.js); every other constant is the same for every
#: task, so one template of each kernel serves them all.
_SIZES = ["N_LEAVES", "N_NODES"]
_PEEL_OFFSETS = ["INPUT_CODES", "INPUT_WEIGHTS", "INPUT_FREQS"]
#: The constants of the closed form of the placement and of its niche grid
#: (placement._place_constants).
_PLACE = (["ONE_MINUS_W"] + _indexed("A_INV", "MBARY", count=4)
          + _indexed("RHS_OFF", "P3_", count=2)
          + ["BIN_ORIGIN", "INV_CELL", "BIN_OFFSET", "N_GRID", "SINK", "PLACE"]
          + _indexed("VERTEX_NICHE", count=3))
#: The role of the quartet pair kernel in the kernel files.
PAIR_ROLE = "pairs.quartet"
#: The offsets of the packed quartet tables (placement._tables).
_QUARTET_OFFSETS = ["DATA_LEAVES", "DATA_ANCHOR_TOP", "DATA_ANCHOR_X"]
TASK_CONSTANTS = {
    "archive.": ["SDIM"],
    "walk.": _SIZES + ["N4", "PEEL_BLOCK", "MOVE_STRIDE", "MOVE_TAIL", "SINK"],
    "stage.matrices": ["S", "MODEL_U_HI", "MODEL_U_LO", "MODEL_LAMBDA_HI", "MODEL_LAMBDA_LO",
                       "MODEL_R_HI", "MODEL_R_LO"],
    "stage.moves": _SIZES + ["K_STEPS", "SCRATCH", "OUT_STRIDE", "SPR_T", "NNI_T", "SLIDE_T",
                             "SIGMA", "SCALE_WIDTH", "SCALE_SQUARINGS"],
    "stage.orders": _SIZES,
    "stage.peel": ["N_STATES"] + _SIZES + ["N_INNER", "N_PATTERNS", "PEEL_BLOCK", "BLOCKS",
                                           "AMINO"] + _PEEL_OFFSETS,
    "stage.product": ["N_PATTERNS"] + _PEEL_OFFSETS,
    "stage.placement": (_SIZES + _indexed("N_REF", count=3)
                        + _indexed("DATA_KEYS", "DATA_LENGTHS", "DATA_LEAVES", count=3)
                        + _indexed("C", "T", "S_COUNT", count=3) + _PLACE),
    # The quartet column dispatch and the quartet placement
    # (placement.columns_source and placement_source).  The column dispatch
    # runs a fixed number of workgroups for each walker, so its header holds
    # the walker count.
    "stage.columns": (_SIZES + ["N_INNER", "N_QUARTETS", "WALKERS"] + _QUARTET_OFFSETS),
    "stage.quartet_placement": (_SIZES + _QUARTET_OFFSETS
                                + ["N_QUARTETS", "RHO", "K_SCALE"]
                                + _indexed("ANCHOR_S", count=3) + _PLACE),
    # The quartet pair kernel (hifuku.wgsl.pairs.pairs_source).  The size of
    # the sample is that of the elites' shared taxa, which the page knows when
    # it has the elites.  The scale constant is that of the framework.
    PAIR_ROLE: ["N_QUARTETS", "K_SCALE"],
}


def template_names(role: str) -> list:
    """The constants of :data:`TASK_CONSTANTS` for kernel ``role``, with the
    walker-count layout for the archive's kernels and the walk's glue, whose
    headers hold it."""
    names = []
    for prefix, group in TASK_CONSTANTS.items():
        if role == prefix or (prefix.endswith(".") and role.startswith(prefix)):
            names += group
    if role.startswith(("archive.", "walk.")):
        names += layout_names()
    return names


_CONST_LINE = re.compile(r"^const ([A-Za-z0-9_]+): ([^=]+?) = (.+);$", re.M)


def template_values(role: str, source: str) -> dict:
    """The literal of each constant of :func:`template_names` in ``source``,
    as the source writes it, for example ``128u``; a constant that the source
    does not declare is absent."""
    names = set(template_names(role))
    return {m[1]: m[3] for m in _CONST_LINE.finditer(source) if m[1] in names}


def kernel_template(role: str, source: str) -> str:
    """``source`` with the literal of each constant of
    :func:`template_names` replaced by ``{NAME}``.  Raises when a constant of
    the role's group that is not of the layout is missing, so that a change
    of a kernel generator cannot leave a task's constant in the template."""
    names = set(template_names(role))
    found = set()

    def replace(m):
        if m[1] not in names:
            return m[0]
        found.add(m[1])
        return f"const {m[1]}: {m[2]} = {{{m[1]}}};"

    template = _CONST_LINE.sub(replace, source)
    missing = set(template_names(role)) - set(layout_names()) - found
    if missing:
        raise RuntimeError(f"kernel {role} declares no constant {', '.join(sorted(missing))}")
    return template


def write_examples(app: Path) -> None:
    """Write the alignment files of each example dataset and the manifest
    ``examples/index.json`` into ``app``.

    The function copies each file of the study byte for byte, with its own
    name.  Thus the page gives an example the same dataset id as a drop of
    the study's folder.  The manifest gives the name of each example and
    its files.  The files are in the order of their stems, which is the
    order of the genes on the page.  The function first removes the folder
    of the examples, so no file of an earlier export stays."""
    import shutil

    root = app / "examples"
    shutil.rmtree(root, ignore_errors=True)
    manifest = {"schema": 1, "examples": {}}
    for key, (folder, pattern, _model) in DATASETS.items():
        paths = sorted(folder.glob(pattern), key=lambda p: (p.stem, p.name))
        if not paths:
            raise FileNotFoundError(f"no alignments match {folder / pattern}")
        (root / key).mkdir(parents=True)
        for path in paths:
            shutil.copyfile(path, root / key / path.name)
        manifest["examples"][key] = {"name": EXAMPLE_NAMES[key],
                                     "files": [p.name for p in paths]}
    _dump(root / "index.json", manifest)


def defaults_file(frameworks: Path) -> dict:
    """What the page needs to build a framework from a reader's alignments:
    the settings ``hifuku charts`` takes by default (model, metric weight,
    occupancy floor), the default run parameters, and the constants and
    layout, which are the same for every dataset apart from the occupancy
    floor.  The function reads them from the framework file of each dataset
    in ``frameworks``.  An export whose datasets differ in anything else is
    refused."""
    from hifuku.constants import METRIC_W, MIN_TAXON_OCCUPANCY

    files = {d: json.loads((frameworks / f"{d}.json").read_text()) for d in DATASETS}
    shared = {}
    for part in ("constants", "layout", "requested"):
        values = {d: {k: v for k, v in f[part].items() if k != "min_occupancy"}
                  for d, f in files.items()}
        first, *rest = DATASETS
        for d in rest:
            if values[d] != values[first]:
                differ = sorted(k for k in values[first] if values[d].get(k) != values[first][k])
                raise RuntimeError(f"the {part} of {first} and {d} differ in {differ}")
        shared[part] = values[first]
    shared["constants"]["min_occupancy"] = float(MIN_TAXON_OCCUPANCY)
    return {"schema": 1,
            "settings": {"model": "auto", "w": float(METRIC_W),
                         "min_occupancy": float(MIN_TAXON_OCCUPANCY)},
            **shared}


def shared_kernels(by_dataset: dict) -> dict:
    """The kernel file of each variant, one for every dataset.  An export
    whose datasets have different templates of a kernel in one variant is
    refused.  The datasets differ in their taxa and their models, so equal
    templates show that the placeholders hold every constant that the size
    of a task and its model set, and that a reader's own data can use the
    same kernels."""
    first, *rest = DATASETS
    for d in rest:
        for variant, k in by_dataset[d].items():
            want = by_dataset[first][variant]["templates"]
            if k["templates"] != want:
                differ = sorted(r for r in want if k["templates"].get(r) != want[r])
                raise RuntimeError(f"{variant}: the templates of {', '.join(differ)} differ "
                                   f"between {first} and {d}")
    return by_dataset[first]


def add_kernels(kernels: dict, other: dict, name: str) -> None:
    """Add the kernels of the export ``name`` to the kernel files ``kernels``.

    A role that both hold must have the same template, so that one kernel
    file serves the frameworks of both metrics.  A role that only ``other``
    holds, such as a kernel of the quartet metric, is added.

    Raises
    ------
    RuntimeError
        If a role that both hold has two templates.
    """
    for variant, k in other.items():
        into = kernels[variant]
        for role, digest in k["templates"].items():
            if into["templates"].setdefault(role, digest) != digest:
                raise RuntimeError(f"{variant}: the template of {role} of {name} differs "
                                   f"from that of the other examples")
            into["sources"][digest] = k["sources"][digest]


def fill_template(template: str, values: dict) -> str:
    """The source of a kernel template, for the literals ``values``."""
    return re.sub(r"\{([A-Z0-9_]+)\}", lambda m: values[m[1]], template)


def device_inputs(ctx, params, handle, backend, start_states) -> dict:
    """The data from which the browser builds a task's setup for any walker
    count: the task's sizes, the packed alignment, the chart's placement
    tables, the model's words, the seed of the walkers' generators and the
    state of the start tree.  They are computed with the helpers that
    ``WgslWalk`` calls, apart from the recorded setup, which writes the same
    words."""
    from hifuku.pruning import _leaf_rows
    from hifuku.wgsl import placement, pmat, walker
    from hifuku.wgsl.walk import walker_buffers

    walk_tree = handle.canon_seeds[0]
    alignment, model = ctx.alignment, ctx.model
    codes = alignment.patterns[_leaf_rows(walk_tree, alignment, model)]
    # For a quartet chart, the placement of the gene gives the tables and the
    # triangle that places the walkers, and the rows of its sample (N_g, or
    # every quartet when the taxa give fewer) size the column buffer.
    quartet = handle.placement
    triangle = None if quartet is None else quartet.triangle
    chart = placement.chart_data(walk_tree, ctx.anchors, ctx.triangle, params.cell,
                                 params.origin, backend._extent(ctx, params.origin, triangle),
                                 placement=quartet)
    buffers = walker_buffers(int(handle.n_leaves), int(handle.n_nodes),
                             int(model.n_states), int(codes.shape[1]),
                             0 if chart.quartet is None else chart.quartet.n)
    return {
        "sizes": {"n_leaves": int(handle.n_leaves), "n_nodes": int(handle.n_nodes),
                  "n_patterns": int(codes.shape[1]), "n_states": int(model.n_states),
                  "K": int(params.walk_steps)},
        "peel_inputs": _b64(walker._inputs(codes, alignment.weights, model.freqs).words),
        "place_data": _b64(placement._tables(chart).words),
        "model": _b64(pmat._model_buffer(model).words),
        # The model as given, from which the page builds the words above with
        # the shared construction and eigensolver (docs/app/model.js).
        "model_params": {"exchangeabilities": [float(x) for x in model.exchangeabilities],
                         "freqs": [float(x) for x in model.given_freqs]},
        "rng_seed": int(params.seed),
        "start_state": _b64(np.asarray(start_states, dtype=np.float32).ravel()),
        # The walk's buffers in the order they are made, as 32-bit words per
        # walker.
        "walk_buffers": [[name, int(count * np.dtype(dtype).itemsize // 4)]
                         for name, (dtype, count) in buffers.items()],
    }


def prepare_task(run, task, variant) -> tuple:
    """Prepare and seed one survey in ``variant``, recorded; return the task's
    record, its kernels by role, and the open handle and backend."""
    from hifuku import driver
    from hifuku.constants import WEBGPU_DEFAULT_LIMITS
    from hifuku.seal import params_dict
    from hifuku.device_backend import seed_state
    from hifuku.wgsl import archive as warchive
    from hifuku.wgsl import device, likelihood
    from hifuku.wgsl.backend import WgslBackend, _walker_bytes
    from hifuku.wgsl.resident import recording

    saved = likelihood._CHOSEN.get("choice")
    likelihood._CHOSEN["choice"] = variant
    try:
        with device.limited(**WEBGPU_DEFAULT_LIMITS):
            backend = WgslBackend()
            ctx = run.context(task)
            requested = driver._resolve_cell(ctx, run.params)
            # For a quartet chart, N_g of the gene, as run_survey sets it
            # before the engine sizes the run.
            ctx = driver._resolve_quartet_sample(ctx, requested, task, warn=False)
            params = _fitted(ctx, requested)
            with recording() as log:
                handle = backend.prepare(ctx, params)
                backend.seed(handle)
            # The seed placement the device made: the browser makes its own
            # with the same kernels, and web/test/setup.test.js compares it.
            arch = handle.archive
            n = arch.occupied_slots()
            placed = {"niches": [int(v) for v in arch.read("niche", 0, n)],
                      "fits": [float(v) for v in arch.read("fitness", 0, n)],
                      "places": [[float(v) for v in row] for row in arch.read("place", 0, n)]}
            start_states = [seed_state(t, handle.n_nodes, handle.n_leaves)
                            for t in handle.canon_seeds]
    finally:
        if saved is None:
            likelihood._CHOSEN.pop("choice", None)
        else:
            likelihood._CHOSEN["choice"] = saved
    roles = _roles(handle)
    role_of = {code: role for role, code in roles.items()}
    arch = handle.archive
    per_checkpoint = params.passes_per_checkpoint * params.variations_per_pass
    n_off, n_side, grid_lo, sink = handle.grid
    n_stats = 2 * (warchive._MOVES_PAIR + warchive.N_MOVE_TYPES
                   * len(warchive.MOVE_COUNTERS))
    record = {
        "gene": task.gene, "chart": int(task.chart), "task_digest": task.digest,
        "params": params_dict(params),
        "per_checkpoint": int(per_checkpoint),
        "n_checkpoints": int(max(1, params.n_iters // per_checkpoint)),
        "asks_for_a_halt": bool(params.halt and not params.force_full_run),
        "n_sites": int(driver._site_count(ctx)),
        "M": int(params.n_walkers), "K": int(params.walk_steps),
        "n_nodes": int(handle.n_nodes), "n_leaves": int(handle.n_leaves),
        "canon": list(handle.canon),
        "grid": {"n_off": int(n_off), "n_side": int(n_side),
                 "grid_lo": float(grid_lo), "sink": int(sink)},
        "pool": {"capacity": arch.capacity, "state_dim": arch.state_dim,
                 "n_cand": arch.n_cand, "n_niche": arch.n_niche,
                 "cand": {k: int(v) for k, v in arch._cand.items()},
                 "pool": {k: int(v) for k, v in arch._pool.items()},
                 "stats": {"S_SLOTS": warchive._S_SLOTS, "S_DROPPED": warchive._S_DROPPED,
                           "S_BEST": warchive._S_BEST, "S_MIN": warchive._S_MIN,
                           "GAIN_PAIR": warchive._GAIN_PAIR,
                           "MOVES_PAIR": warchive._MOVES_PAIR, "words": n_stats}},
        "walk": {"sink": int(handle.walk.sink), "n_side": int(handle.walk.n_side),
                 "move_stride": int(handle.walk._move_stride),
                 "peel_blocks": int(handle.walk._peel_blocks)},
        "host_rng": _rng_state(handle.rng),
        "setup": _ops(log, role_of, bool(variant.needs_runtime)),
        "inputs": {**device_inputs(ctx, params, handle, backend, start_states),
                   # The parameters as the run asks for them, before the
                   # driver settles the niche side: the page settles it from
                   # the chart and the gene (docs/app/inputs.js, parseTask).
                   "requested": params_dict(run.params),
                   # The bytes one walker adds to each of the largest bindings,
                   # from which a device's walker count follows.
                   "walker_bytes": [int(b) for b in
                                    _walker_bytes(ctx, requested.walk_steps).values()]},
        "seed": placed,
    }
    if handle.placement is not None:
        # N_g, the size of the placement sample of the gene, which the page
        # reads from the framework file and does not compute, and the
        # workgroups of one walker's column dispatch.
        from hifuku.constants import WGSL_QUARTET_COLUMN_GROUPS
        record["quartet_n"] = int(handle.placement.n)
        record["walk"]["column_groups"] = WGSL_QUARTET_COLUMN_GROUPS
    return record, roles, handle, backend


#: The fields of a task's record that follow its walker count.  The page sizes
#: each task to the walker count its device holds (setup.js, sizedTask), so
#: the export leaves them out.
_SIZED = ("M", "params", "per_checkpoint", "n_checkpoints")
_SIZED_POOL = ("capacity", "n_cand", "cand", "pool")
#: The device inputs the page computes from a task's parsed data
#: (docs/app/inputs.js, completeTask), and so the export leaves out.  The
#: model's parameters are among them: the page reads the model from the
#: framework's label (@hifuku/phylo/models.js, frameworkModel).
_COMPUTED_INPUTS = ("sizes", "peel_inputs", "place_data", "model", "start_state",
                    "model_params")


def _unsized(record: dict) -> dict:
    """``record`` as the export holds it: without the fields that follow its
    walker count, and without the device inputs and the grid, which the page
    computes from the parsed data."""
    out = {k: v for k, v in record.items() if k not in _SIZED and k != "grid"}
    out["pool"] = {k: v for k, v in record["pool"].items() if k not in _SIZED_POOL}
    out["inputs"] = {k: v for k, v in record["inputs"].items() if k not in _COMPUTED_INPUTS}
    return out


def export_dataset(dataset: str, frameworks: Path, metric: str,
                   fixture: str | None = None) -> tuple:
    """Write the framework file, and return the kernels of each variant and,
    by gene, what Python made at the export's walker count: the task as the
    page makes it (inputs.js, makeTask), the walker count, the recorded
    setup, and the digest of each kernel in each variant.

    ``metric`` is the tree metric of the framework.  The function writes the
    framework file to ``frameworks/<fixture>.json``, and ``fixture`` is by
    default the dataset.  The framework file of a quartet framework also
    holds the constants of the metric and N_g of each gene
    (:func:`quartet_fields`)."""
    from hifuku.constants import (
        ARCHIVE_N_ITERS_QUICK, ARCHIVE_WALK_M, DEVICE_PASSES_PER_CHECKPOINT, GAIN_FIXED_BITS,
        HALT_QD_GUARD_DOUBLINGS, HALT_QD_GUARD_VARIATIONS, HALT_QD_MIN_CHECKPOINTS,
        ANCHOR_Q_MIN, B_FRAC_THRESHOLD, _SMACOF_ITERS, _SMACOF_TOL,
        JACOBI_MAX_SWEEPS, LANDSCAPE_PEAKS, METRIC_MIN_SHARED_TAXA, _SATURATED_DIST,
        LANDSCAPE_QUANTILES, MOVE_COUNTERS, PARENT_TIER_TOP, WALKER_PROBE_BUCKET_OCTAVES,
        WALKER_PROBE_FRACTION, WALKER_PROBE_KNEE_EXPONENT,
        WALKER_PROBE_PASSES, WALKER_PROBE_SMALLEST, WALKER_PROBE_WARMUP,
        WENDLAND_SUPPORT_FACTOR,
        WEBGPU_DEFAULT_LIMITS, WGSL_RUNTIME_GROUP, WGSL_WORKGROUP_SIZE,
        ARCHIVE_CELL, QUARTET_FLOOR_BINS, QUARTET_MIN_TAXA, QUARTET_N, QUARTET_QUALITY_DELTA,
        QUARTET_RHO, QUARTET_SALT, QUARTET_SECOND_ORDER_TOLERANCE,
        QUARTET_PAIR_SUBMIT, QUARTET_PAIR_THREADS, WGSL_QUARTET_COLUMN_GROUPS)
    from hifuku.precision import QUARTET_X_STAR
    from hifuku.device_backend import _OCCUPIED
    from hifuku.params import SelectionParams
    from hifuku.precision import anchor_snap
    from hifuku.survey_io import SurveyRun
    from hifuku.walk_state import EMPTY_FITNESS
    from dataclasses import fields
    from hifuku.digest import DIGEST_SCHEME
    from hifuku.params import DIGESTED_FIELDS, ArchiveParams
    from hifuku.wgsl import archive as warchive
    from hifuku.wgsl.archive import _CAND_FIELDS, _POOL_FIELDS, N_MOVE_TYPES
    from hifuku.wgsl.placement import _COLUMN_WORDS, _OUT_STRIDE as _PLACE_OUT_STRIDE
    from hifuku.wgsl.walk import _PEEL_STRIDE
    from hifuku.wgsl.walker import SITE_BYTES
    from hifuku.wgsl.arithmetic import ARITHMETICS
    from hifuku.wgsl.likelihood import choose_arithmetic

    from hifuku.batch import WorkSpec

    fixture = fixture or dataset
    framework, _spec, batch = framework_for(dataset, metric)
    # The genes that the chart choice assigns to chart 0.  Any gene of the
    # dataset can be surveyed on any chart, so every gene gets a task on
    # chart 0, and the assignment is kept for the page to show.
    chart_genes = list(batch.work[0].genes)
    batch.work = [WorkSpec(chart=0, genes=list(framework.labels))]
    batch.params = {**batch.params, "seed": SEED}
    run = SurveyRun.prepare(batch, framework, device="wgsl")
    tasks = [t for t in run.tasks if t.chart == 0]

    records, kernels = [], {}
    # What Python made for each task at the export's walker count: its setup,
    # and the digest of each kernel in each variant.  The page builds both
    # itself; web/test/setup.test.js compares them with these.
    recorded = {}
    chosen = choose_arithmetic()
    for task in tasks:
        first = None
        for variant in ARITHMETICS:
            record, roles, handle, _backend = prepare_task(run, task, variant)
            handle.archive.resident.release()
            name = _variant_name(variant)
            k = kernels.setdefault(name, {"schema": 3, "variant": name,
                                          "templates": {}, "sources": {}})
            # Each kernel as one template for every task, with a placeholder
            # for each constant that the task or the run sets, which the page
            # computes.  Two tasks that gave different templates would mean a
            # constant missing from TASK_CONSTANTS, so the export refuses.
            # The pair kernel of a quartet framework is no part of a task's
            # setup, so it goes to the kernel file only.
            for role, code in exported_roles(roles, handle.placement).items():
                template = kernel_template(role, code)
                digest = _sha(template)
                if k["templates"].setdefault(role, digest) != digest:
                    raise RuntimeError(f"{dataset}/{task.gene}: the template of kernel {role} in "
                                       f"variant {name} differs from that of an earlier task")
                k["sources"][digest] = template
            made = recorded.setdefault(task.gene, {"M": record["M"], "params": record["params"],
                                                   "kernels": {}})
            made["kernels"][name] = {role: _sha(code) for role, code in roles.items()}
            if handle.placement is not None and variant == chosen:
                # The anchor distances on the placement taxa of the gene and
                # the literals of the quartet placement kernel, which follow
                # from them.  The page computes the distances with exp and
                # log of its own, so its digest of that kernel can differ in
                # the last bits of a vertex, and
                # web/test/quartet.test.js compares these values instead.
                made["triangle"] = {"n": int(handle.placement.n),
                                    **triangle_record(handle.placement.triangle)}
                made["constants"] = template_values(
                    "stage.quartet_placement", roles["stage.quartet_placement"])
            # The setup names kernels by role, so it is the same in every
            # variant; one record serves them all.
            setup = record.pop("setup")
            # The seed placement is the device's, which the page makes
            # itself, so it goes to the fixture only.  A variant that this
            # device does not support can give other bits, so the fixture
            # holds the seed of the variant the device chooses, which the
            # page chooses too.
            seed = record.pop("seed")
            if variant == chosen:
                made["seed"] = seed
            if first is None:
                first = record
                made["setup"] = setup
                made["task"] = _unsized(record)
                records.append(record)
            else:
                differs = [part for part, same in (("record", record == first),
                                                   ("setup", setup == made["setup"]))
                           if not same]
                if differs:
                    raise RuntimeError(
                        f"{dataset}/{task.gene}: the {' and '.join(differs)} of variant "
                        f"{name} differ from those of {_variant_name(ARITHMETICS[0])}")
    chart = framework.charts[0]
    framework_file = {
        "schema": 1, "dataset": dataset,
        "framework_digest": framework.digest(), "model": framework.model,
        "metric_w": float(framework.metric_w),
        # The chart as the recipe names it: its anchors and label.  The page
        # builds the taxa, the anchor trees and the chart's vertices from the
        # texts below; Python's are in web/fixtures/host_math.json.
        "chart": {"index": 0, "anchors": list(chart.anchors), "label": chart.label,
                  "genes": chart_genes},
        # The text of every alignment the framework read, from which the page
        # builds each gene's alignment and neighbor-joining tree, the anchors
        # included.  The trees Python built are in web/fixtures/host_math.json.
        "alignments": {a.label: _alignment_text(a) for a in framework.alignments},
        "constants": {
            "workgroup_size": WGSL_WORKGROUP_SIZE, "runtime_group": WGSL_RUNTIME_GROUP,
            "gain_fixed_bits": GAIN_FIXED_BITS, "n_move_types": N_MOVE_TYPES,
            "move_counters": list(MOVE_COUNTERS),
            "empty_fitness": float(EMPTY_FITNESS), "occupied": float(_OCCUPIED),
            "landscape_levels": [float(x) for x in np.linspace(0.0, 1.0, LANDSCAPE_QUANTILES)],
            "landscape_peaks": LANDSCAPE_PEAKS,
            "halt_qd_guard_doublings": HALT_QD_GUARD_DOUBLINGS,
            "halt_qd_guard_variations": HALT_QD_GUARD_VARIATIONS,
            "parent_tier_top": PARENT_TIER_TOP,
            # What the page needs to size a survey for its own walker count:
            # the walker cap, the rule of the fitted cadence, and the limits
            # under which the recorded setups were made.
            "archive_walk_m": ARCHIVE_WALK_M,
            "device_passes_per_checkpoint": DEVICE_PASSES_PER_CHECKPOINT,
            "halt_qd_min_checkpoints": HALT_QD_MIN_CHECKPOINTS,
            # The sweep cap of the shared eigensolver (docs/app/model.js).
            "jacobi_max_sweeps": JACOBI_MAX_SWEEPS,
            # What the page needs to build its trees and its cell: the cap of
            # the distance corrections, the framework's occupancy floor, and
            # the branch-score metric's floor of shared taxa and anchor snap.
            "saturated_dist": float(_SATURATED_DIST),
            "min_occupancy": float(framework.min_occupancy),
            "metric_min_shared_taxa": METRIC_MIN_SHARED_TAXA,
            "anchor_snap": [float(x) for x in anchor_snap()],
            # The checks a chart must pass (AnchorTriangle.from_anchors).
            "b_frac_threshold": float(B_FRAC_THRESHOLD),
            "anchor_q_min": float(ANCHOR_Q_MIN),
            # Chart selection (charts.smacof, SelectionParams).
            "smacof_iters": _SMACOF_ITERS, "smacof_tol": float(_SMACOF_TOL),
            "selection_tol": float(SelectionParams().tol),
            # The quartet framework build (metric.quartet.scale_constant,
            # QuartetMetric.assess, quality_floor, charts._chart_misfit and
            # anchor_triangle.quartet_sample_size): the cap and the salt of
            # the sample, the scaled length x*, the weight of the rate term,
            # the floor of placement taxa, the false-pass level and the
            # length groups of the floor, the share of the second-order term
            # in N_g, and the cell of N_g.  The salt is decimal text, because
            # it does not fit the integers that JSON readers hold exactly.
            # The workgroups of the column dispatch for each walker, and the
            # invocations of a workgroup and the most pairs in one submit of
            # the pair kernel, go into the quartet fields of a framework that
            # the page builds, as quartet_fields writes them.
            "quartet_n": QUARTET_N, "quartet_salt": str(QUARTET_SALT),
            "quartet_column_groups": WGSL_QUARTET_COLUMN_GROUPS,
            "quartet_pair_threads": QUARTET_PAIR_THREADS,
            "quartet_pair_submit": QUARTET_PAIR_SUBMIT,
            "quartet_x_star": float(QUARTET_X_STAR), "quartet_rho": float(QUARTET_RHO),
            "quartet_min_taxa": QUARTET_MIN_TAXA,
            "quartet_quality_delta": float(QUARTET_QUALITY_DELTA),
            "quartet_floor_bins": QUARTET_FLOOR_BINS,
            "quartet_second_order_tolerance": float(QUARTET_SECOND_ORDER_TOLERANCE),
            "quartet_cell": float(ARCHIVE_CELL),
            "export_limits": dict(WEBGPU_DEFAULT_LIMITS),
            # The record sizes of the walk's kernels and the offsets of the
            # pool's statistics, from which the page sizes a task's buffers
            # (inputs.js, buildTask).
            # The digests' scheme, and the digested run parameters with the
            # kind of number each holds, which json.dumps writes as 5.0 for a
            # float and 5 for an int (digest.task_digest).
            "digest_scheme": DIGEST_SCHEME,
            "digested_params": {f.name: ("float" if "float" in str(f.type) else
                                         "int" if "int" in str(f.type) else "other")
                                for f in fields(ArchiveParams) if f.name in DIGESTED_FIELDS},
            "peel_record_words": int(_PEEL_STRIDE),
            "place_out_words": int(_PLACE_OUT_STRIDE),
            # The words of the quartet column buffer for each quartet of the
            # placement sample (placement.column_words).
            "column_words": int(_COLUMN_WORDS),
            "site_bytes": int(SITE_BYTES),
            "pool_stats": {"S_SLOTS": warchive._S_SLOTS, "S_DROPPED": warchive._S_DROPPED,
                           "S_BEST": warchive._S_BEST, "S_MIN": warchive._S_MIN,
                           "GAIN_PAIR": warchive._GAIN_PAIR, "MOVES_PAIR": warchive._MOVES_PAIR},
            # The walker probe's rule (hifuku.walker_probe), its buckets, and
            # the release that keys its cache.
            "walker_probe_fraction": WALKER_PROBE_FRACTION,
            "walker_probe_smallest": WALKER_PROBE_SMALLEST,
            "walker_probe_bucket_octaves": WALKER_PROBE_BUCKET_OCTAVES,
            "walker_probe_knee_exponent": WALKER_PROBE_KNEE_EXPONENT,
            "walker_probe_passes": WALKER_PROBE_PASSES,
            "walker_probe_warmup": WALKER_PROBE_WARMUP,
            # The support of the contour view's smoothed surface, as a
            # multiple of Shepard's density radius (utils.wendland_grid).
            "wendland_support_factor": WENDLAND_SUPPORT_FACTOR,
            # The budget of the page's quick survey.  The full survey's
            # budget is the run's own n_iters, the cap of hifuku run.
            "budget_quick": ARCHIVE_N_ITERS_QUICK,
            "hifuku_version": _release()},
        # The fields of the candidate buffer and of the pool, in order, with
        # their words per slot: the offsets of a kernel template's layout.
        "layout": {"cand_fields": [[n, int(w)] for n, w in _CAND_FIELDS],
                   "pool_fields": [[n, int(w)] for n, w in _POOL_FIELDS]},
        # The run's parameters as the batch asks for them, the same for every
        # task.  The page makes each gene's task from them (inputs.js,
        # makeTask); Python's tasks are in web/fixtures/setup.json.
        "requested": records[0]["inputs"]["requested"],
    }
    if any(r["inputs"]["requested"] != framework_file["requested"] for r in records):
        raise RuntimeError(f"{dataset}: the tasks ask for different run parameters")
    if framework.metric == "quartet":
        framework_file["dataset"] = fixture
        framework_file.update(quartet_fields(framework, records))
    _dump(frameworks / f"{fixture}.json", framework_file)
    return kernels, recorded


def triangle_record(tri) -> dict:
    """The triangle of three anchors under the quartet metric, as the page
    computes it.

    ``n_quartets`` holds the rows of the sample of each pair, in the order
    of ``dist``.  ``dist`` holds the anchor distances d12, d13 and d23, and
    ``bound`` the bound on the difference between two float64 readings of
    each, from precision.quartet_distance_error.  ``vertices`` are the
    vertices of the triangle.
    """
    from hifuku.precision import quartet_distance_error
    metric = tri.tree_metric
    anchors = (tri.r1, tri.r2, tri.r3)
    edges = max(t.n_nodes for t in anchors) - 1
    pairs = ((0, 1), (0, 2), (1, 2))
    dist = [float(tri.dist[i, j]) for i, j in pairs]
    rows = [len(metric._sample_for(anchors[i], anchors[j])) for i, j in pairs]
    bound = []
    for d, n in zip(dist, rows):
        first = quartet_distance_error(n, "float64", d, edges, metric.rho)
        bound.append(first + quartet_distance_error(n, "float64", d + first, edges, metric.rho))
    return {"n_quartets": rows, "dist": dist, "bound": bound,
            "vertices": [[float(v) for v in np.asarray(p).ravel()[:2]]
                         for p in (tri.P1, tri.P2, tri.P3)]}


def quartet_fields(framework, records) -> dict:
    """The fields of the framework file of a quartet framework.

    ``metric`` names the metric.  ``quartet`` holds the constants of the
    metric that the framework stores: the scale constant k_F, the cap of the
    sample size, the salt of the sample seed as decimal text (it does not
    fit the integers that JSON readers hold exactly), the weight rho of the
    rate term and the scaled length x*.  It also holds the floor of
    placement taxa, the cell that ``"auto"`` gives, and the workgroups of
    the column dispatch for each walker, and the invocations of a workgroup
    and the most pairs in one submit of the pair kernel.  ``quartet_n``
    holds N_g of each gene on the chart, which a survey stores, so that the
    page uses the sample that Python uses and does not compute N_g again.
    """
    from hifuku.constants import (ARCHIVE_CELL, QUARTET_MIN_TAXA, QUARTET_PAIR_SUBMIT,
                                  QUARTET_PAIR_THREADS, WGSL_QUARTET_COLUMN_GROUPS)
    return {
        "metric": "quartet",
        "quartet": {"k": float(framework.quartet_k), "n": int(framework.quartet_n),
                    "salt": str(int(framework.quartet_salt)),
                    "rho": float(framework.quartet_rho),
                    "x_star": float(framework.quartet_x_star),
                    "min_taxa": QUARTET_MIN_TAXA, "auto_cell": float(ARCHIVE_CELL),
                    "column_groups": WGSL_QUARTET_COLUMN_GROUPS,
                    "pair_threads": QUARTET_PAIR_THREADS,
                    "pair_submit": QUARTET_PAIR_SUBMIT},
        "quartet_n": {r["gene"]: int(r["quartet_n"]) for r in records},
    }


# -- fixtures for the JavaScript tests -------------------------------------------

def params_fixture(requested: dict) -> dict:
    """Python's fitted parameters and variation budget, for the requested
    parameters of an exported task varied over every field that the fit
    reads, at two walker counts."""
    import itertools
    from hifuku.params import ArchiveParams
    from hifuku.seal import params_dict
    cases = []
    for walkers, cadence, halt, full, rule, window, steps, n in itertools.product(
            ("auto", 64), ("auto", 5000), (True, False), (False, True),
            ("qd_score", "rate"), (requested["rate_window"], 7), (1, 3), (96, 512)):
        asked = {**requested, "n_walkers": walkers, "checkpoint_every": cadence,
                 "halt": halt, "force_full_run": full, "halt_rule": rule,
                 "rate_window": window, "walk_steps": steps}
        try:
            fitted = ArchiveParams.from_record(asked).fitted(n)
        except ValueError:
            continue    # a combination the parameters refuse
        cases.append({"requested": asked, "n": n, "fitted": params_dict(fitted),
                      "variation_budget": int(fitted.variation_budget)})
    return {"cases": cases}


def tree_record(tree) -> dict:
    """A parsed tree as the page reads it: the leaf names, the parent and
    child links, and the edge lengths, with null for the root's, which has no
    edge."""
    return {"n_leaves": int(tree.n_leaves), "n_nodes": int(tree.n_nodes),
            "names": list(tree.names[:tree.n_leaves]),
            "parent": [int(v) for v in tree.parent],
            "left_child": [int(v) for v in tree.left_child],
            "right_child": [int(v) for v in tree.right_child],
            "edge_len": [float(x) if np.isfinite(x) else None for x in tree.edge_len]}


def located_records(framework) -> list:
    """Where archive.locate_tree places each gene's NJ tree on chart 0, as it
    is (an anchor's own tree lands on its vertex) and with every branch length
    times 1.1 (a tree off the vertices)."""
    import copy
    from hifuku.archive import locate_tree
    triangle = framework.charts[0].triangle
    out = []
    for info in sorted(framework.alignments, key=lambda a: a.label):
        for scale in (1.0, 1.1):
            tree = copy.deepcopy(info.nj_tree)
            if scale != 1.0:
                tree.edge_len = tree.edge_len * scale
            lam1, lam2, z = locate_tree(tree, framework.taxon_table, triangle)
            out.append({"gene": info.label, "scale": scale,
                        "lambda": [float(lam1), float(lam2)], "z": float(z)})
    return out


def selection_record(framework) -> dict:
    """Chart selection over every gene of ``framework``, as ``hifuku charts``
    makes it (charts.chart_table, ChartTable.select, assign_genes), with each
    gene's NJ tree as its anchor and the framework's topology weight."""
    import warnings
    from hifuku.charts import LooseAnchorFrameWarning, assign_genes, chart_table
    from hifuku.metric import BranchScoreMetric
    labels = sorted(a.label for a in framework.alignments)
    trees = [framework.alignment(label).nj_tree for label in labels]
    # The fixture carries the misfit of every gene on every triple, which the
    # page's tests read, so this asks for the whole array rather than the
    # charts that were chosen.
    table = chart_table(trees, labels, BranchScoreMetric(w=framework.metric_w),
                        measure_fit=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LooseAnchorFrameWarning)
        rows = table.select()
    anchors, genes = assign_genes(table, rows)

    def finite(matrix):
        return [[None if not np.isfinite(x) else float(x) for x in row] for row in np.atleast_2d(matrix)]

    return {"labels": labels, "D": finite(table.D), "B": finite(table.B),
            "triples": table.triples.tolist(), "Q": finite(table.Q)[0],
            "fit": finite(table.fit), "rows": [int(r) for r in rows],
            "error": float(table.reconstruction_error(rows)),
            "anchors": [list(a) for a in anchors], "genes": genes}


def chart_vertices(dataset: str) -> list:
    """The vertices of chart 0 of ``dataset``'s branch score framework, as
    Python builds it."""
    framework, _spec, _batch = framework_for(dataset, "branch_score")
    tri = framework.charts[0].triangle
    return [[float(v) for v in np.asarray(p).ravel()[:2]] for p in (tri.P1, tri.P2, tri.P3)]


def _alignment_text(info) -> str:
    """The text of an alignment the framework read, from the bytes it holds."""
    if info.source is None:
        raise RuntimeError(f"the framework holds no bytes of the alignment {info.label}, "
                           f"so the page cannot read it")
    return info.source.decode("utf-8")


def parsed_task(ctx, params, extent: float) -> dict:
    """The parsed data from which the page computes a task's device inputs:
    its start trees, its alignment (labels, patterns as bytes, weights), and
    the extent of the niche grid.  The cell and the origin are in the
    requested parameters, and the anchors and the taxa belong to the
    framework."""
    aln = ctx.alignment
    patterns = np.ascontiguousarray(aln.patterns, dtype=np.uint8)
    return {"start_trees": [tree_record(t) for t in ctx.start_trees],
            "alignment": {"labels": list(aln.index.labels),
                          "n_patterns": int(patterns.shape[1]),
                          "patterns": base64.b64encode(patterns.tobytes()).decode("ascii"),
                          "weights": [int(w) for w in aln.weights]},
            "extent": float(extent)}


def host_inputs(ctx, params, extent: float) -> dict:
    """A task's device inputs computed on the host, with the helpers that
    DeviceBackend.prepare and WgslWalk call: the peel inputs, the placement
    tables, the start states and the niche grid."""
    from hifuku.device_backend import seed_state
    from hifuku.pruning import _leaf_rows
    from hifuku.walk_state import canon_leaf_names, device_grid, relabel_to
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.wgsl import placement, walker

    seeds = list(ctx.start_trees)
    for t in (*seeds, *ctx.anchors):
        _set_global_leaf_indices(t, ctx.taxon_table)
    canon = canon_leaf_names(seeds[0], ctx.taxon_table)
    canon_seeds = [relabel_to(t, canon, ctx.taxon_table) for t in seeds]
    walk_tree = canon_seeds[0]
    codes = ctx.alignment.patterns[_leaf_rows(walk_tree, ctx.alignment, ctx.model)]
    chart = placement.chart_data(walk_tree, ctx.anchors, ctx.triangle, params.cell,
                                 params.origin, extent)
    n_off, n_side, grid_lo, sink = device_grid(params.cell, params.origin, extent)
    return {
        "peel_inputs": _b64(walker._inputs(codes, ctx.alignment.weights, ctx.model.freqs).words),
        "place_data": _b64(placement._tables(chart).words),
        "start_state": _b64(np.asarray([seed_state(t, walk_tree.n_nodes, walk_tree.n_leaves)
                                        for t in canon_seeds], dtype=np.float32).ravel()),
        "grid": {"n_off": int(n_off), "n_side": int(n_side), "grid_lo": float(grid_lo),
                 "sink": int(sink)}}


def restricted_cases(ctx) -> list:
    """Placement tables for walk trees over subsets of a gene's taxa, so that
    each anchor is restricted to fewer taxa than it holds: one leaf removed,
    about a quarter and about three fifths removed (chains of collapsed
    nodes), and only the taxa on one side of an anchor's root (the
    restriction drops that anchor's root).  Each subset keeps at least the
    taxa a distance needs (METRIC_MIN_SHARED_TAXA); a dataset whose anchors
    have no root side that large has no case of the last kind."""
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.constants import METRIC_MIN_SHARED_TAXA
    from hifuku.tree_io import _collect_subtree_leaves
    from hifuku.wgsl import placement

    base = ctx.start_trees[0]
    for t in (base, *ctx.anchors):
        _set_global_leaf_indices(t, ctx.taxon_table)
    names = list(base.names[:base.n_leaves])
    least = METRIC_MIN_SHARED_TAXA
    rng = np.random.default_rng(SEED)
    subsets = {}
    if len(names) - 1 >= least:
        subsets["one removed"] = names[1:]
    for label, size in (("a quarter removed", len(names) - len(names) // 4),
                        ("three fifths removed", 2 * len(names) // 5)):
        size = max(least, size)
        if size < len(names) - 1:
            subsets[label] = sorted(rng.choice(names, size=size, replace=False).tolist())
    for k, a in enumerate(ctx.anchors):
        sides = [[a.names[i] for i in _collect_subtree_leaves(int(child), a.left_child,
                                                              a.right_child, a.n_leaves)]
                 for child in (a.left_child[a.root], a.right_child[a.root])]
        side = set(max(sides, key=len))
        keep = [n for n in names if n in side]
        if least <= len(keep) < len(names):
            subsets[f"one side of the root of anchor {k}"] = keep
            break
    cases = []
    for label, keep in subsets.items():
        walk = base.restrict(keep)
        tables = placement._tables(placement.chart_data(walk, ctx.anchors))
        cases.append({"label": label, "walk": tree_record(walk),
                      "place_data": _b64(tables.words)})
    return cases


def archives_fixture() -> dict:
    """Archives of the synthetic example's alignments as zipfile, tarfile and
    gzip write them, base64-encoded, with the alignment files each should
    give and the files it should skip.  Each archive holds the alignments
    in a folder, a README, and the files that the Finder of macOS adds to an
    archive (__MACOSX/, ._ files, .DS_Store)."""
    import gzip
    import io
    import tarfile
    import zipfile

    framework, _spec, _batch = framework_for("synthetic_2d", "branch_score")
    texts = {f"aln/{a.label}.fasta": a.source for a in framework.alignments}
    extra = {"aln/README.txt": b"Three simulated genes.\n",
             "__MACOSX/aln/._geneA.fasta": b"\x00\x05\x16\x07",
             "aln/.DS_Store": b"\x00\x00\x00\x01Bud1"}
    long_name = "aln/" + "nested-folder-with-a-long-name/" * 4 + "geneC-long.fasta"

    def zipped(method) -> bytes:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", compression=method) as z:
            z.writestr(zipfile.ZipInfo("aln/"), b"")
            for name, data in {**texts, **extra}.items():
                z.writestr(name, data)
        return out.getvalue()

    def tarred(fmt, mode="w") -> bytes:
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode=mode, format=fmt) as t:
            for name, data in {**texts, **extra}.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
            if fmt == tarfile.PAX_FORMAT:
                data = texts["aln/geneC.fasta"]
                info = tarfile.TarInfo(long_name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
        return out.getvalue()

    genes = sorted(texts)
    cases = [
        ("genes.zip", zipped(zipfile.ZIP_DEFLATED), genes),
        ("genes-stored.zip", zipped(zipfile.ZIP_STORED), genes),
        ("genes.tar", tarred(tarfile.USTAR_FORMAT), genes),
        ("genes.tar.gz", tarred(tarfile.GNU_FORMAT, "w:gz"), genes),
        ("genes-pax.tgz", tarred(tarfile.PAX_FORMAT, "w:gz"), genes + [long_name]),
        ("geneA.fasta.gz", gzip.compress(texts["aln/geneA.fasta"], mtime=0), ["geneA.fasta"]),
    ]
    return {"texts": {name: data.decode("utf-8") for name, data in texts.items()},
            "cases": [{"name": name, "data": base64.b64encode(data).decode("ascii"),
                       "alignments": wanted,
                       "skipped": ["aln/README.txt"] if len(wanted) > 1 else []}
                      for name, data, wanted in cases]}


def built_framework_record(framework) -> dict:
    """The framework that ``hifuku charts`` and then ``hifuku framework
    build`` make from the alignments of ``framework`` with the default
    settings, each alignment a file named by its label: its taxa, model
    label, charts with their genes, digest, and the digest of every task
    with the default run parameters.  The page builds the same framework
    from the same texts (inputs.js, buildFramework)."""
    import tempfile
    import types
    from hifuku.cli import _select_charts
    from hifuku.constants import METRIC_W, MIN_TAXON_OCCUPANCY
    from hifuku.framework import Framework
    from hifuku.seal import params_dict
    from hifuku.survey_io import SurveyRun

    labels = sorted(a.label for a in framework.alignments)
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for label in labels:
            path = Path(folder) / f"{label}.fasta"
            path.write_bytes(framework.alignment(label).source)
            paths.append(path)
        args = types.SimpleNamespace(model="auto", w=METRIC_W, min_occupancy=MIN_TAXON_OCCUPANCY,
                                     metric="branch_score")
        choice = _select_charts(args, paths, labels)
        spec, batch = choice.spec, choice.batch
        built = Framework.build(spec)
        run = SurveyRun.prepare(batch, built, device="wgsl")
        chart_genes = [list(unit.genes) for unit in batch.work]
        tasks = [{"chart": int(t.chart), "gene": t.gene, "task_digest": t.digest} for t in run.tasks]
        requested = params_dict(run.params)
        # One more chart, as a recipe that names it adds it: the first triple
        # of the labels, in sorted order, that the selection did not choose
        # and that makes a usable chart.
        import dataclasses
        import itertools
        from hifuku.batch import WorkSpec
        taken = {frozenset(c) for c in spec.charts}
        extra = None
        for triple in itertools.combinations(labels, 3):
            if frozenset(triple) in taken:
                continue
            wider = dataclasses.replace(spec, charts=[*spec.charts, triple], chart_labels=[])
            try:
                with_extra = Framework.build(wider)
            except ValueError:
                continue
            batch.work = [WorkSpec(chart=len(spec.charts), genes=[labels[0]])]
            batch.framework = wider
            extra_run = SurveyRun.prepare(batch, with_extra, device="wgsl")
            extra = {"anchors": list(triple), "framework_digest": with_extra.digest(),
                     "task": {"gene": labels[0], "task_digest": extra_run.tasks[0].digest}}
            break
    return {"settings": {"model": "auto", "w": float(METRIC_W),
                         "min_occupancy": float(MIN_TAXON_OCCUPANCY)},
            "taxa": list(built.taxon_table.labels), "model": built.model,
            "charts": [{"anchors": list(c.anchors), "label": c.label, "genes": chart_genes[i]}
                       for i, c in enumerate(built.charts)],
            "framework_digest": built.digest(), "requested": requested, "tasks": tasks,
            "extra": extra}


def host_math_tasks(dataset: str) -> dict:
    """The parsed data and the host-computed device inputs of every task of
    ``dataset`` on chart 0, and the framework's taxa and anchor trees."""
    from hifuku import driver
    from hifuku.batch import WorkSpec
    from hifuku.survey_io import SurveyRun
    from hifuku.wgsl.backend import WgslBackend

    framework, _spec, batch = framework_for(dataset, "branch_score")
    batch.work = [WorkSpec(chart=0, genes=list(framework.labels))]
    batch.params = {**batch.params, "seed": SEED}
    run = SurveyRun.prepare(batch, framework, device="wgsl")
    from hifuku.anchor_triangle import triangle_quality
    chart = framework.charts[0]
    tri = chart.triangle
    Q, _lo, _hi = triangle_quality(tri.P1, tri.P2, tri.P3)
    out = {"taxa": list(framework.taxon_table.labels),
           "anchors": list(chart.anchors),
           "anchor_trees": {a: tree_record(framework.alignment(a).nj_tree) for a in chart.anchors},
           # The chart as AnchorTriangle.from_anchors built it: the anchors'
           # distances and B_frac, its vertices and its quality.
           "chart": {"dist": tri.dist.tolist(), "qual": tri.qual.tolist(),
                     "vertices": [[float(v) for v in np.asarray(p).ravel()[:2]]
                                  for p in (tri.P1, tri.P2, tri.P3)],
                     "Q": float(Q)},
           "selection": selection_record(framework),
           "located": located_records(framework),
           # The parts of the framework digest that the page makes, and the
           # digest (digest.framework_digest).
           "digest": {"framework": framework.digest(),
                      "charts": [list(c.anchors) for c in framework.charts],
                      "nj_newick": {a.label: a.nj_tree.as_newick() for a in framework.alignments},
                      "alignment_sha256": {a.label: a.alignment_sha256 for a in framework.alignments}},
           "built": built_framework_record(framework),
           "tasks": {}}
    backend = WgslBackend()
    for task in (t for t in run.tasks if t.chart == 0):
        ctx = run.context(task)
        # The page takes the anchors from the framework, in the chart's order.
        if [tree_record(t) for t in ctx.anchors] != [out["anchor_trees"][a] for a in chart.anchors]:
            raise RuntimeError(f"{dataset}/{task.gene}: the run's anchors are not the "
                               f"framework's, in the chart's order")
        params = driver._resolve_cell(ctx, run.params)
        extent = backend._extent(ctx, params.origin)
        if not out.get("restricted"):
            out["restricted"] = restricted_cases(ctx)
        out["tasks"][task.gene] = {"cell": float(params.cell), "origin": float(params.origin),
                                   "model_params": {
                                       "exchangeabilities": [float(x) for x in
                                                             ctx.model.exchangeabilities],
                                       "freqs": [float(x) for x in ctx.model.given_freqs]},
                                   "parsed": parsed_task(ctx, params, extent),
                                   "inputs": host_inputs(ctx, params, extent)}
    return out


def host_math_fixture(vertex_sets: dict, datasets=()) -> dict:
    """Python's host-computed values, for the page to equal bit for bit.

    Every shipped model, and a GTR model with unequal rates and frequencies:
    the inputs, the symmetric matrix, the eigensystem, the roots of the
    frequencies and the packed words.  For each chart of ``vertex_sets``,
    the trilateration constants.  For each of ``datasets``, the parsed data
    and the device inputs of every task (:func:`host_math_tasks`).  JSON
    holds each binary64 value exactly.
    """
    from types import SimpleNamespace

    from hifuku import substitution
    from hifuku.anchor_triangle import trilateration_arrays
    from hifuku.wgsl import pmat

    models = {"jc69": substitution.jc69(),
              "gtr": substitution.gtr([1.3, 4.1, 0.7, 1.1, 5.2, 1.0],
                                      [0.31, 0.19, 0.22, 0.28]),
              "lg": substitution.lg(), "wag": substitution.wag(), "jtt": substitution.jtt()}

    def floats(a):
        return np.asarray(a, dtype=np.float64).tolist()

    from hifuku.constants import JACOBI_MAX_SWEEPS

    out = {"jacobi_max_sweeps": JACOBI_MAX_SWEEPS, "models": {}, "charts": {}}
    for name, m in models.items():
        out["models"][name] = {
            "exchangeabilities": floats(m.exchangeabilities), "freqs": floats(m.given_freqs),
            "pi": floats(m.freqs), "sqrt_pi": floats(m.sqrt_pi),
            "inv_sqrt_pi": floats(m.inv_sqrt_pi), "S": floats(m.S),
            "eigvals": floats(m.eigvals), "U": floats(m.U),
            "words": _b64(pmat._model_buffer(m).words)}
    for name, (p1, p2, p3) in vertex_sets.items():
        A_inv, M_inv, rhs_off, P3 = trilateration_arrays(
            SimpleNamespace(P1=np.array(p1), P2=np.array(p2), P3=np.array(p3)))
        out["charts"][name] = {"vertices": [list(p1), list(p2), list(p3)],
                               "a_inv": floats(A_inv), "m_bary_inv": floats(M_inv),
                               "rhs_off": floats(rhs_off), "p3": floats(P3)}
    out["datasets"] = {dataset: host_math_tasks(dataset) for dataset in datasets}
    return out


def landscape_fixture(constants: dict) -> dict:
    from hifuku.landscape import landscape_row
    rng = np.random.default_rng(99)
    cases = []
    for _ in range(50):
        n = int(rng.integers(0, 80))
        cells = rng.choice(169, size=min(n, 169), replace=False)
        ij = np.stack([cells // 13 - 6, cells % 13 - 6], axis=1)
        logl = np.round(rng.normal(-1500.0, 8.0, size=len(cells)) * 2) / 2
        floor = float(logl.min() + rng.uniform(0, 10)) if len(cells) else -1510.0
        row = landscape_row(ij, logl, floor)
        cases.append({"ij": ij.tolist(), "logl": logl.tolist(), "floor": floor,
                      "row": [_finite(v) for v in row]})
    return {"constants": {k: constants[k] for k in ("landscape_levels", "landscape_peaks")},
            "cases": cases}


def wendland_fixture() -> dict:
    """Scattered values smoothed by hifuku.utils.wendland_grid onto small
    grids, with its default support, for the chart widget's contour view."""
    from hifuku.constants import WENDLAND_SUPPORT_FACTOR
    from hifuku.utils import density_radius, wendland_grid
    rng = np.random.default_rng(7)
    cases = []
    for n_points, n_grid in ((3, 5), (12, 9), (40, 17), (90, 25)):
        points = rng.uniform(-0.3, 1.2, size=(n_points, 2))
        values = rng.normal(-1500.0, 6.0, size=n_points)
        xs = np.linspace(points[:, 0].min(), points[:, 0].max(), n_grid)
        ys = np.linspace(points[:, 1].min(), points[:, 1].max(), n_grid)
        X, Y = np.meshgrid(xs, ys)
        area = (xs[-1] - xs[0]) * (ys[-1] - ys[0])
        support = WENDLAND_SUPPORT_FACTOR * density_radius(n_points, area)
        Z = wendland_grid(points, values, X, Y, support=support)
        cases.append({"points": points.tolist(), "values": values.tolist(), "n": n_grid,
                      "support": float(support),
                      "grid": [None if np.ma.is_masked(v) else float(v) for v in Z.ravel()]})
    return {"cases": cases}


def halt_fixture() -> dict:
    from hifuku.constants import HALT_QD_GUARD_DOUBLINGS, HALT_QD_GUARD_VARIATIONS
    from hifuku.driver import _qd_decision
    rng = np.random.default_rng(7)
    cases = []
    # The last ten cases have checkpoints of a few variations, as a device
    # fit at one walker has, so that the guard in variations decides there.
    for k in range(40):
        n = int(rng.integers(3, 40)) if k < 30 else int(rng.integers(20, 300))
        per = int(rng.integers(256, 4096)) if k < 30 else int(rng.integers(8, 400))
        v = np.arange(n) * per
        scale = rng.uniform(2, 20) * per
        counts = np.floor(50 * (1 - np.exp(-v / scale))) + 1
        sums = -1500.0 * counts + rng.uniform(50, 500) * (1 - np.exp(-v / scale))
        minima = np.full(n, -1505.0)
        tau = float(rng.uniform(0.1, 0.5))
        history = [(float(x), 0, 0.0, float("nan"), float("nan")) for x in v]
        rows = list(zip(sums.tolist(), counts.tolist(), minima.tolist()))
        halts, beta = [], []
        for i in range(n):
            h, b, _, _ = _qd_decision(history[: i + 1], rows[: i + 1], tau)
            halts.append(bool(h))
            beta.append(None if b is None else float(b))
        cases.append({"variations": v.astype(float).tolist(), "sums": sums.tolist(),
                      "counts": counts.tolist(), "minima": minima.tolist(), "tau": tau,
                      "halts": halts, "beta": beta})
    return {"guard_doublings": HALT_QD_GUARD_DOUBLINGS,
            "guard_variations": HALT_QD_GUARD_VARIATIONS, "cases": cases}


#: The gene of the synthetic example whose survey the fixtures and the
#: benchmarks run.
APP_GENE = "geneB"


def app_task():
    """``(run, task, framework)``: the survey of gene B of the synthetic
    example, as the page exports it.  The JavaScript fixtures come from it,
    and ``scripts/bench.py``'s ``app_survey`` workload and the browser
    benchmark both time it."""
    from hifuku.survey_io import SurveyRun
    framework, _spec, batch = framework_for("synthetic_2d", "branch_score")
    batch.work = [w for w in batch.work if w.chart == 0]
    batch.params = {**batch.params, "seed": SEED}
    run = SurveyRun.prepare(batch, framework, device="wgsl")
    task = next(t for t in run.tasks if t.gene == APP_GENE)
    return run, task, framework


def gpu_fixtures() -> dict:
    """The pass, Newick and survey fixtures, from the synthetic dataset's
    task of gene B, in the arithmetic this device chooses."""
    import dataclasses

    from hifuku.constants import WEBGPU_DEFAULT_LIMITS
    from hifuku.driver import run_survey
    from hifuku.walk_state import tree_from_state
    from hifuku.wgsl import device
    from hifuku.wgsl.backend import WgslBackend
    from hifuku.wgsl.likelihood import choose_arithmetic

    run, task, framework = app_task()
    record, _roles, handle, _backend = prepare_task(run, task, choose_arithmetic())
    with device.limited(**WEBGPU_DEFAULT_LIMITS):
        M = record["M"]
        slots = [0] * M
        parents = [record["seed"]["niches"][0]] * M
        handle.walk.run_pass(slots, parents)
        cand = handle.walk.candidates()
        _gain, best, _moves = handle.archive.counters()
        pass_fixture = {"gene": "geneB", "M": M, "slots": slots, "parent_niches": parents,
                        "seed": record["seed"],
                        "niche": cand["niche"].reshape(-1).tolist(),
                        "fitness": [float(f) for f in cand["fitness"].reshape(-1)],
                        "flag": cand["flag"].reshape(-1).tolist(),
                        "best": float(best)}
        # Threads claim pool slots in the order they finish, so the slots are
        # read in niche order, which a run does not change.
        n = handle.archive.occupied_slots()
        order = np.argsort(handle.archive.read("niche", 0, n), kind="stable")[:50]
        all_states = handle.archive.read_states(0, n)
        states = [all_states[int(s)] for s in order]
        newick = {"cases": [{"state": [float(x) for x in s], "canon": record["canon"],
                             "n_nodes": record["n_nodes"], "n_leaves": record["n_leaves"],
                             "newick": tree_from_state(s, record["canon"], record["n_nodes"],
                                                       record["n_leaves"],
                                                       framework.taxon_table).as_newick()}
                            for s in states]}
        handle.archive.resident.release()
        # At the export's walker count, not at one the walker probe times on
        # this machine, so that the page's test can run the same survey.
        params = dataclasses.replace(run.params, n_walkers=M)
        result = run_survey(WgslBackend(), run.context(task), params, monitor=False)
    logl = [e.logL for e in result.archive.elites.values()]
    survey = {"gene": "geneB", "M": int(M), "n_keys": int(result.archive.n_filled),
              "best": float(max(logl)), "halted": bool(result.halted),
              "n_history": int(len(result.history)), "halt_iter": int(result.halt_iter)}
    return {"pass": pass_fixture, "pass_m96": pass_at(run, task, OTHER_WALKERS),
            "newick": newick, "survey": survey}


#: A walker count other than the export's, at which the page builds a setup
#: and runs one pass, to compare with Python's pass at the same count.
OTHER_WALKERS = 96


def pass_at(run, task, walkers: int) -> dict:
    """One pass from the seeded pool of ``task`` at ``walkers`` walkers, with
    every walker's parent the seed: the candidates and the best fitness."""
    import dataclasses
    import types
    from hifuku.constants import WEBGPU_DEFAULT_LIMITS
    from hifuku.wgsl import device
    from hifuku.wgsl.likelihood import choose_arithmetic

    # prepare_task reads a run's context and parameters only.
    sized = types.SimpleNamespace(
        context=run.context, params=dataclasses.replace(run.params, n_walkers=walkers))
    record, _roles, handle, _backend = prepare_task(sized, task, choose_arithmetic())
    with device.limited(**WEBGPU_DEFAULT_LIMITS):
        M = record["M"]
        slots = [0] * M
        parents = [record["seed"]["niches"][0]] * M
        handle.walk.run_pass(slots, parents)
        cand = handle.walk.candidates()
        _gain, best, _moves = handle.archive.counters()
        handle.archive.resident.release()
    return {"gene": task.gene, "M": M, "slots": slots, "parent_niches": parents,
            "seed": record["seed"],
            "niche": cand["niche"].reshape(-1).tolist(),
            "fitness": [float(f) for f in cand["fitness"].reshape(-1)],
            "flag": cand["flag"].reshape(-1).tolist(), "best": float(best)}


#: The gene of the quartet framework whose pass the page compares with
#: Python's.  It is not an anchor of chart 0, so its trees are not at a
#: vertex.
QUARTET_GENE = "primase"


def quartet_pass(dataset: str) -> dict:
    """One pass of the quartet framework's task of QUARTET_GENE from its seeded
    pool, with every walker's parent the seed: the niche, the flag and the
    place (lambda1, lambda2) of each candidate, and the bound on the
    difference of each place between two device readings.  Each device
    reading of a coordinate is within ``quartet_lambda_error`` at float32,
    with the reduction of a workgroup and the float-float closed form, of
    the exact coordinate, which the float64 host reading of the candidate's
    tree locates."""
    from hifuku.archive import _set_global_leaf_indices
    from hifuku.batch import WorkSpec
    from hifuku.constants import WEBGPU_DEFAULT_LIMITS, WGSL_WORKGROUP_SIZE
    from hifuku.precision import quartet_lambda_error
    from hifuku.survey_io import SurveyRun
    from hifuku.walk_state import tree_from_state
    from hifuku.wgsl import device
    from hifuku.wgsl.likelihood import choose_arithmetic

    framework, _spec, batch = framework_for(dataset, "quartet")
    batch.work = [WorkSpec(chart=0, genes=[QUARTET_GENE])]
    batch.params = {**batch.params, "seed": SEED}
    run = SurveyRun.prepare(batch, framework, device="wgsl")
    task = next(t for t in run.tasks if t.chart == 0)
    record, _roles, handle, _backend = prepare_task(run, task, choose_arithmetic())
    with device.limited(**WEBGPU_DEFAULT_LIMITS):
        M = record["M"]
        slots = [0] * M
        parents = [record["seed"]["niches"][0]] * M
        handle.walk.run_pass(slots, parents)
        cand = handle.walk.candidates()
        handle.archive.resident.release()
    placement = handle.placement
    tri, metric = placement.triangle, placement.triangle.tree_metric
    n = len(metric.sample)
    states = cand["state"].reshape(-1, cand["state"].shape[-1])
    bounds = []
    for state in states:
        tree = tree_from_state(state, record["canon"], record["n_nodes"], record["n_leaves"],
                               framework.taxon_table)
        _set_global_leaf_indices(tree, framework.taxon_table)
        squared = placement.triangle.tree_metric.anchor_distances(tree, placement.table) ** 2
        edges = max(t.n_nodes for t in (tree, tri.r1, tri.r2, tri.r3)) - 1
        bounds.append(2.0 * quartet_lambda_error(squared, tri, n, "float32", edges, metric.rho,
                                                 placement="float-float",
                                                 threads=WGSL_WORKGROUP_SIZE))
    return {"gene": task.gene, "M": M, "slots": slots, "parent_niches": parents,
            "seed": record["seed"], "niche": cand["niche"].reshape(-1).tolist(),
            "flag": cand["flag"].reshape(-1).tolist(),
            "lam": [[float(x) for x in row] for row in cand["lam"].reshape(-1, 2)],
            "bound": bounds}


def mst_has_no_near_tie(squared, bound) -> bool:
    """Whether every step of Prim's algorithm has a margin larger than the bounds.

    ``squared`` is the matrix of ``d^2`` of n points, and ``bound`` holds the
    bound on the difference between a device value and the float64 value of
    each entry.  Prim's algorithm from point 0 (as
    :func:`hifuku.fidelity.minimum_spanning_tree_of_distances` runs it) takes,
    at each step, the shortest of the edges from the points inside the tree to
    the points outside it.  The check holds when, at each step, every other
    such edge is longer than the chosen edge by more than the sum of the two
    bounds.

    The check is sufficient for the same tree from device values.  Suppose
    that the inside points are the same at a step.  The device value of the
    chosen edge is at most its float64 value plus its bound.  The device value
    of any other edge from the inside to the outside is greater than that, so
    the chosen edge is still the unique shortest, with the same end points.
    By induction, the trees are equal.  The check does not need an edge to be
    unique in float64, so an exact tie fails it.

    Parameters
    ----------
    squared, bound : numpy.ndarray
        ``(n, n)`` symmetric float64.

    Returns
    -------
    bool
        True for fewer than three points, which have no competing edges.
    """
    squared = np.asarray(squared, dtype=np.float64)
    bound = np.asarray(bound, dtype=np.float64)
    n = squared.shape[0]
    inside = np.zeros(n, dtype=bool)
    inside[0] = True
    for _step in range(n - 1):
        into, out = np.flatnonzero(inside), np.flatnonzero(~inside)
        d = squared[np.ix_(into, out)]
        b = bound[np.ix_(into, out)]
        flat = int(np.argmin(d))
        if d.size > 1:
            others = np.ones(d.size, dtype=bool)
            others[flat] = False
            if (d.ravel()[others] - b.ravel()[others]).min() <= d.ravel()[flat] + b.ravel()[flat]:
                return False
        inside[out[flat % len(out)]] = True
    return True


def _square_matrix(condensed, n: int) -> np.ndarray:
    """The symmetric matrix, with a zero diagonal, of a condensed upper triangle."""
    matrix = np.zeros((n, n), dtype=np.float64)
    i, j = np.triu_indices(n, 1)
    matrix[i, j] = matrix[j, i] = condensed
    return matrix


#: The sizes of the subsets of elites that the pair fixture tries, largest
#: first, and the fewest elites that it takes.
_PAIR_FIXTURE_SIZES = (32, 24, 16, 12, 8, 6)
_PAIR_FIXTURE_MIN_ELITES = _PAIR_FIXTURE_SIZES[-1]


def _subset_without_near_tie(squared, bound):
    """The indices of a subset of points whose minimum spanning tree has no near-tie.

    The subsets are every k-th point from each offset, for the sizes of
    ``_PAIR_FIXTURE_SIZES`` from the largest.  The first subset that passes
    :func:`mst_has_no_near_tie` is returned.  The device bound on a
    ``d^2`` is far larger than the gaps among the many pairs of a whole
    survey's elites, so a whole survey has a near-tie and a subset is needed.

    Returns
    -------
    dict or None
        ``size``, ``stride`` and ``offset`` of the subset, and ``indices``,
        the points ``offset + stride k`` for k below ``size``, as a list of
        int.  None when no subset passes.
    """
    n = squared.shape[0]
    for size in _PAIR_FIXTURE_SIZES:
        if size > n:
            continue
        stride = n // size
        for offset in range(stride):
            chosen = np.arange(offset, offset + stride * size, stride)
            sub = np.ix_(chosen, chosen)
            if mst_has_no_near_tie(squared[sub], bound[sub]):
                return {"size": size, "stride": stride, "offset": offset,
                        "indices": [int(k) for k in chosen]}
    return None


def _surveyed_gene(framework, batch, gene: str):
    """``(archive, quartet_n)`` of a survey of ``gene`` on chart 0, at the quick
    budget, or None when the gene shares too few taxa with the anchors."""
    import dataclasses

    from hifuku.anchor_triangle import PlacementFloorError
    from hifuku.batch import WorkSpec
    from hifuku.constants import ARCHIVE_N_ITERS_QUICK, WEBGPU_DEFAULT_LIMITS
    from hifuku.driver import run_survey
    from hifuku.survey_io import SurveyRun
    from hifuku.wgsl import device
    from hifuku.wgsl.backend import WgslBackend

    batch.work = [WorkSpec(chart=0, genes=[gene])]
    batch.params = {**batch.params, "seed": SEED}
    run = SurveyRun.prepare(batch, framework, device="wgsl")
    task = next(t for t in run.tasks if t.chart == 0)
    params = dataclasses.replace(run.params, n_iters=ARCHIVE_N_ITERS_QUICK)
    try:
        with device.limited(**WEBGPU_DEFAULT_LIMITS):
            result = run_survey(WgslBackend(), run.context(task), params, monitor=False)
    except PlacementFloorError:
        return None
    return result.archive, int(result.quartet_n)


def quartet_fixtures(dataset: str) -> tuple:
    """The fixtures of the quartet tools: ``(pairs, layers)``.

    A short survey of one gene of the quartet framework gives the elites.  The
    gene is QUARTET_GENE, or else the first gene of the dataset with at least
    ``_PAIR_FIXTURE_MIN_ELITES`` elites and a subset of them with no
    near-tie (:func:`mst_has_no_near_tie`).  ``pairs["skipped"]`` names each
    gene that came first and was not used, with the reason.

    ``pairs`` holds, for the elites of the survey, as the minimum spanning
    tree of a survey view draws them
    (:meth:`hifuku.widgets.SurveyView.show_mst`):

    - ``newick`` and ``keys``: the tree and the niche of each elite of a
      subset, which is every k-th elite of the survey (the bound on a device
      ``d^2`` is larger than the gaps among the many pairs of all the elites,
      so a whole survey has a near-tie), ``n_elites``: the elites of the
      survey, and ``subset``: its ``size``, ``stride`` and ``offset``, and
      ``indices``, the positions of the chosen elites among the survey's
      elites in the order of the archive;
    - ``taxa`` and ``taxa_global``: the labels and the global indices of the
      sample's taxa, and ``sample``: its quartets as rows of global indices;
    - ``columns``: the SHA-256 digests of the bytes of the ``top`` and
      ``central`` arrays of :func:`hifuku.wgsl.pairs.pair_columns` of the
      chosen elites on the sample, as ``top_sha256`` and ``central_sha256``,
      and ``s``, the mean total quartet length of each;
    - ``squared``: ``d^2`` of the numba distances, float64, as the upper
      triangle in row-major order, and ``bound``: the bound on the
      difference of a device value from each
      (:func:`hifuku.wgsl.pairs.pair_squared_bounds`);
    - ``edges`` and ``extension``: the float64 tree and its extension factor;
    - ``x``: the elites' positions on the anchor distances on the placement
      taxa of the gene;
    - ``no_near_tie``: the result of :func:`mst_has_no_near_tie`, always True.

    ``layers`` holds a few of the elites with the place that
    :func:`hifuku.archive.locate_tree` gives each on that placement, and one
    tree that lacks a placement taxon, with the error of ``locate_tree``.

    The distances are those of the sample on the taxa that all the elites
    share (:func:`hifuku.ordination.cloud_sample`), the sample that the
    chart fidelity uses, and not the placement sample of N_g quartets.
    """
    framework, _spec, batch = framework_for(dataset, "quartet")
    genes = [QUARTET_GENE] + [g for g in framework.labels if g != QUARTET_GENE]
    skipped = {}
    for gene in genes:
        surveyed = _surveyed_gene(framework, batch, gene)
        if surveyed is None:
            skipped[gene] = "below the floor of placement taxa"
            continue
        made = _gene_fixtures(framework, gene, *surveyed)
        if isinstance(made, str):
            skipped[gene] = made
            continue
        pairs, layers = made
        pairs["skipped"] = skipped
        return pairs, layers
    raise RuntimeError(f"no gene of {dataset} gave a quartet survey with "
                       f"{_PAIR_FIXTURE_MIN_ELITES} elites and no near-tie: {skipped}")


def _gene_fixtures(framework, gene: str, archive, quartet_n: int):
    """``(pairs, layers)`` of the survey ``archive`` of ``gene``, as
    :func:`quartet_fixtures` describes them, or the reason, as text, that the
    survey gives none: too few elites, or a near-tie in every subset."""
    from hifuku.archive import locate_tree
    from hifuku.fidelity import minimum_spanning_tree_of_distances, mst_extension
    from hifuku.ordination import cloud_sample
    from hifuku.precision import quartet_lambda_error
    from hifuku.wgsl.pairs import pair_columns, pair_squared_bounds

    table = framework.taxon_table
    keys = list(archive.elites)
    if len(keys) < _PAIR_FIXTURE_MIN_ELITES:
        return f"{len(keys)} elites"
    trees = [archive.tree_at(key) for key in keys]
    metric = framework.charts[0].triangle.tree_metric
    on_sample = metric.with_sample(cloud_sample(trees, metric))
    i, j = np.triu_indices(len(trees), 1)
    distance = on_sample.pair_distance_function(trees)(np.column_stack([i, j]))
    bound = pair_squared_bounds(on_sample, trees, distance ** 2)
    n_all = len(trees)
    subset = _subset_without_near_tie(_square_matrix(distance ** 2, n_all),
                                      _square_matrix(bound, n_all))
    if subset is None:
        return "a near-tie in every subset tried"
    chosen = subset["indices"]
    keys = [keys[k] for k in chosen]
    trees = [trees[k] for k in chosen]
    D = _square_matrix(distance, n_all)[np.ix_(chosen, chosen)]
    i, j = np.triu_indices(len(chosen), 1)
    squared = D[i, j] ** 2
    bound = _square_matrix(bound, n_all)[np.ix_(chosen, chosen)][i, j]
    edges = minimum_spanning_tree_of_distances(D)
    placed = framework.anchors_on_placement_taxa(0, gene, n=quartet_n)
    x, y, _logL, _z = archive.points(coords="cartesian", anchors=placed)
    X = np.column_stack([x, y])[chosen]
    sample = on_sample.sample
    top, central, s = pair_columns(on_sample, trees, sample)
    columns = {"top_sha256": hashlib.sha256(top.tobytes()).hexdigest(),
               "central_sha256": hashlib.sha256(central.tobytes()).hexdigest(),
               "s": s.tolist()}
    pairs = {
        "gene": gene, "chart": 0, "quartet_n": quartet_n,
        "n_elites": n_all, "subset": subset,
        "keys": [list(map(int, key)) for key in keys],
        "newick": [archive.newick_at(key) for key in keys],
        "taxa_global": [int(t) for t in sample.taxa],
        "taxa": [table.label_of(t) for t in sample.taxa],
        "sample": sample.quartets.tolist(), "columns": columns,
        "squared": [float(v) for v in squared], "bound": [float(v) for v in bound],
        "edges": edges.tolist(), "extension": mst_extension(None, X, edges=edges),
        "x": X.tolist(), "no_near_tie": True,
    }
    # Trees spread over the elites, and the first elite with a placement taxon
    # cut out.
    shown = sorted({0, len(trees) // 3, 2 * len(trees) // 3, len(trees) - 1})
    placement = [table.label_of(t) for t in placed.tree_metric.sample.taxa]
    cases = []
    tolerances = []
    for k in shown:
        lam1, lam2, z = locate_tree(trees[k], table, placed, coords="barycentric")
        x1, y1, _z = locate_tree(trees[k], table, placed, coords="cartesian")
        cases.append({"key": list(map(int, keys[k])), "newick": archive.newick_at(keys[k]),
                      "lam": [lam1, lam2], "xy": [x1, y1], "z": z})
        # Two float64 readings of the place differ by at most twice the bound
        # of one reading (precision.quartet_lambda_error).
        metric = placed.tree_metric
        squared = [float(metric.distance(trees[k], a)) ** 2
                   for a in (placed.r1, placed.r2, placed.r3)]
        edges = max(t.n_nodes for t in (trees[k], placed.r1, placed.r2, placed.r3)) - 1
        tolerances.append(2.0 * quartet_lambda_error(squared, placed, len(metric.sample),
                                                     "float64", edges, metric.rho))
    cut = placement[0]
    short = trees[0].restrict([t for t in trees[0].leaf_labels if t != cut])
    try:
        locate_tree(short, table, placed)
    except ValueError as error:
        refused = str(error)
    else:
        raise RuntimeError("locate_tree placed a tree that lacks a placement taxon")
    layers = {"gene": gene, "quartet_n": quartet_n, "placement_taxa": placement,
              "cases": cases, "lambda_tolerance": max(tolerances),
              "missing": {"newick": short.as_newick(), "removed": cut, "error": refused}}
    return pairs, layers


# -- the quartet framework build ----------------------------------------------------

class MarginError(RuntimeError):
    """A decision of the quartet framework build whose margin is not larger
    than the bound on the difference of two readings, so that a port can
    decide it the other way."""


def _distance_bound(n: int, distance: float, edges: int, rho: float, k_error: float):
    """The bound on two float64 readings of a quartet distance on ``n``
    quartets: the first reading with the first reading's k_F, and the second
    with a k_F within ``k_error`` of it (precision.quartet_distance_error).
    None for an empty sample."""
    from hifuku.precision import quartet_distance_error
    if n == 0 or not math.isfinite(distance):
        return None
    first = quartet_distance_error(n, "float64", distance, edges, rho)
    second = quartet_distance_error(n, "float64", distance + first, edges, rho,
                                    k_error=k_error)
    return first + second


def _groups_record(topology, x) -> tuple:
    """The number of length groups of one tree on a sample, and the SHA-256 of
    its group labels (metric.quartet.length_groups) as int32 little-endian, in
    sample order."""
    from hifuku.constants import QUARTET_FLOOR_BINS
    from hifuku.metric.quartet import length_groups
    labels = length_groups(topology, x, QUARTET_FLOOR_BINS)
    digest = hashlib.sha256(labels.astype("<i4").tobytes()).hexdigest()
    return int(np.unique(labels[labels >= 0]).size), digest


def _scale_record(trees, labels, metric) -> dict:
    """k_F of the framework and the bound on two readings of it, with s and
    cbar of each anchor on its own sample and the bound on two readings of
    each (metric.quartet.scale_constant)."""
    from hifuku.metric.quartet import (_mean_total_length, _sample_rows, _serial_mean,
                                       quartet_columns)
    from hifuku.precision import (quartet_mean_central_length_error,
                                  quartet_mean_total_length_error,
                                  quartet_scale_constant_error)
    anchors, sizes = {}, []
    for label, tree in zip(labels, trees):
        taxa = tuple(sorted({int(g) for g in tree.global_leaf_indices[:tree.n_leaves]}))
        quartets = _sample_rows(taxa, int(metric.n), int(metric.salt))
        _topology, central, pendant = quartet_columns(tree, quartets)
        edges = int(tree.n_nodes) - 1
        n = int(quartets.shape[0])
        sizes.append((n, edges))
        anchors[label] = {
            "n": n, "s": float(_mean_total_length(central, pendant)),
            "c_bar": float(_serial_mean(central)),
            "s_bound": quartet_mean_total_length_error(n, edges, "float64"),
            "c_bar_bound": quartet_mean_central_length_error(n, edges, "float64")}
    k = float(metric.k)
    return {"value": k, "k_bound": quartet_scale_constant_error(sizes, "float64", k),
            "anchors": anchors}


def _pair_records(table, metric, k_bound: float) -> list:
    """For each pair i < j of the pool, the record of its assessment on the
    sample of its shared taxa, with the bounds on two readings of the
    distance, the quality and the floor, and the length groups of each tree."""
    from hifuku.constants import QUARTET_FLOOR_BINS
    from hifuku.metric.quartet import unrelated_baseline
    from hifuku.precision import quartet_floor_error, quartet_quality_error
    trees = table.anchor_trees
    out = []
    for i, j in itertools.combinations(range(len(trees)), 2):
        t1, t2 = trees[i], trees[j]
        shared = np.intersect1d(t1.global_leaf_indices[:t1.n_leaves],
                                t2.global_leaf_indices[:t2.n_leaves])
        edges = max(int(t1.n_nodes), int(t2.n_nodes)) - 1
        record = {"pair": [i, j], "labels": [table.labels[i], table.labels[j]],
                  "taxa_global": [int(t) for t in shared],
                  "dist": _finite(table.D[i, j]), "qual": float(table.B[i, j]),
                  "floor": _finite(table.floor[i, j]),
                  "passes": bool(table.B[i, j] > table.floor[i, j])}
        parts = metric._shape_and_rate(t1, t2)
        if parts is None:
            record.update({"n": 0, "baseline": None, "dist_bound": None, "qual_bound": None,
                           "floor_bound": None, "groups": [0, 0],
                           "groups_digest": [hashlib.sha256(b"").hexdigest()] * 2})
            out.append(record)
            continue
        shape, _rate, (quartets, n_taxa, top1, x1, top2, x2) = parts
        n = int(quartets.shape[0])
        baseline = unrelated_baseline(x1, x2)
        groups = [_groups_record(top1, x1), _groups_record(top2, x2)]
        record.update({
            "n": n, "baseline": float(baseline),
            "dist_bound": _distance_bound(n, float(table.D[i, j]), edges, metric.rho, k_bound),
            "qual_bound": quartet_quality_error(n, "float64", shape, baseline, edges, k_bound),
            "floor_bound": quartet_floor_error(quartets, n_taxa, top1, x1, top2, x2, baseline,
                                               "float64", edges, k_bound, QUARTET_FLOOR_BINS),
            "groups": [g[0] for g in groups], "groups_digest": [g[1] for g in groups]})
        out.append(record)
    return out


def _misfit_records(table, rows, k_bound: float) -> tuple:
    """The misfit of each gene on each chosen chart, and the bound on two
    readings of each (precision.quartet_misfit_error), from the six distances
    on the placement sample of the gene (charts._chart_misfit)."""
    from hifuku.anchor_triangle import anchors_on_placement_taxa
    from hifuku.charts import _triangle_for
    from hifuku.precision import quartet_misfit_error
    measured = table.misfit(rows)
    bounds = np.full(measured.shape, np.nan)
    for column, row in enumerate(rows):
        a, b, c = table.triples[row]
        triangle = _triangle_for(table.anchor_trees, table.D, table.B, a, b, c, table.metric)
        columns = {}
        for g, tree in enumerate(table.gene_trees):
            if not np.isfinite(measured[g, column]):
                continue
            placed = anchors_on_placement_taxa(triangle, tree, columns=columns)
            metric = placed.tree_metric
            four = (tree, placed.r1, placed.r2, placed.r3)
            D = metric.distance_matrix(four, columns)
            n = len(metric.sample)
            anchor = [float(placed.dist[0, 1]), float(placed.dist[0, 2]),
                      float(placed.dist[1, 2])]
            gene = [float(D[0, 1]), float(D[0, 2]), float(D[0, 3])]
            pairs = [(1, 2), (1, 3), (2, 3)]
            anchor_bounds = [_distance_bound(n, d, max(int(four[p].n_nodes), int(four[q].n_nodes)) - 1,
                                             metric.rho, k_bound) for d, (p, q) in zip(anchor, pairs)]
            gene_bounds = [_distance_bound(n, s, max(int(tree.n_nodes), int(four[q].n_nodes)) - 1,
                                           metric.rho, k_bound) for s, q in zip(gene, (1, 2, 3))]
            bounds[g, column] = quartet_misfit_error(float(measured[g, column]), anchor,
                                                     anchor_bounds, gene, gene_bounds)
    return measured, bounds


def _selection_margins(table, tol: float, q_min: float) -> tuple:
    """The rows that ChartTable.select chooses on a table with a floor,
    replayed, and its decisions on
    reconstruction errors: the smallest |error - best_error - tol| of the
    comparison that stops or continues the second stage, and the smallest gap
    between the best candidate of a round and another candidate that covers
    other pairs.  Candidates that cover the same pairs give the same error
    in every reading, and the lower row takes the tie, so they are not
    decisions on a value."""
    usable_rows = np.arange(table.triples.shape[0])
    passes = table.B > table.floor
    keeps = np.isfinite(table.Q) & (table.Q >= q_min) & np.array(
        [bool(passes[a, b] and passes[a, c] and passes[b, c]) for a, b, c in table.triples])
    usable = usable_rows[keeps]
    tolerance = {"margin": math.inf, "item": None}
    order = {"margin": math.inf, "item": None}

    def gaps(stage, candidates, sets, errors, best):
        covered = table.covered_pairs(sets[best])
        for other in range(len(candidates)):
            if other != best and not np.array_equal(table.covered_pairs(sets[other]), covered):
                gap = float(errors[other] - errors[best])
                if gap < order["margin"]:
                    order.update(margin=gap, item=f"{stage}: row {candidates[best]} before "
                                                  f"row {candidates[other]}")

    chosen, uncovered = [], set(range(len(table.labels)))
    while uncovered:
        candidates = [r for r in usable if uncovered & set(table.triples[r].tolist())]
        if not candidates:
            break
        gains = [len(uncovered & set(table.triples[r].tolist())) for r in candidates]
        contenders = [r for r, g in zip(candidates, gains) if g == max(gains)]
        best = 0
        if len(contenders) > 1:
            sets = [chosen + [r] for r in contenders]
            errors = table.reconstruction_errors(sets)
            best = int(np.argmin(errors))
            gaps("the covering stage", contenders, sets, errors, best)
        chosen.append(contenders[best])
        uncovered -= set(table.triples[contenders[best]].tolist())
    error = float(table.reconstruction_errors([chosen])[0])
    while True:
        rest = [r for r in usable if r not in chosen]
        if not rest:
            break
        sets = [chosen + [r] for r in rest]
        errors = table.reconstruction_errors(sets)
        first = int(np.argmin(errors))
        if len(rest) > 1:
            gaps("the adding stage", rest, sets, errors, first)
        step = abs(error - float(errors[first]) - tol)
        if step < tolerance["margin"]:
            tolerance.update(margin=step, item=f"row {rest[first]} against the tolerance "
                                               f"{tol} after rows {sorted(map(int, chosen))}")
        if error - float(errors[first]) <= tol:
            break
        chosen.append(rest[first])
        error = float(errors[first])
    return np.array(sorted(chosen), dtype=int), tolerance, order


def _size_slack(target: float, spread: float, q: int, size: int, final: int,
                cap: int) -> float:
    """The relative change of ``spread / target`` that keeps the final sample
    size, for one size of anchor_triangle.quartet_sample_for_cell: the least
    N with ``spread f(N) <= target``.  A size that sets the final size must
    keep it; a smaller size must stay at or below it."""
    from hifuku.anchor_triangle import quartet_position_error
    if spread == 0.0 or target <= 0.0:
        return math.inf
    slack = math.inf
    binding = min(size, cap) == final
    if binding and final > 1:
        # The size must not fall below the final size.
        slack = min(slack, 1.0 - target / quartet_position_error(final - 1, q, spread))
    if final < q and (not binding or size < cap):
        # The size must not rise above the final size.
        err = quartet_position_error(final, q, spread)
        if err > 0.0:
            slack = min(slack, target / err - 1.0)
    return slack


def _sample_size_record(table, rows, chart_of: dict, taxon_table) -> tuple:
    """N_g of each gene on its chart at the default cell
    (anchor_triangle.quartet_sample_size), with the two sizes of
    quartet_sample_bounds, and the smallest relative change of a spread that
    would change one N_g."""
    from hifuku.anchor_triangle import (quartet_sample_bounds, quartet_sample_for_cell,
                                        quartet_sample_size)
    from hifuku.charts import _triangle_for
    from hifuku.constants import ARCHIVE_CELL, QUARTET_SECOND_ORDER_TOLERANCE
    out, worst = {}, {"margin": math.inf, "item": None}
    for g, gene in enumerate(table.genes):
        row = chart_of.get(gene)
        if row is None:
            continue
        a, b, c = table.triples[row]
        triangle = _triangle_for(table.anchor_trees, table.D, table.B, a, b, c, table.metric)
        tree = table.gene_trees[g]
        cap = int(triangle.tree_metric.n)
        bounds = quartet_sample_bounds(ARCHIVE_CELL, triangle, tree, taxon_table, cap=cap)
        n = quartet_sample_size(ARCHIVE_CELL, triangle, tree, taxon_table, cap=cap, warn=False)
        if n != min(bounds.needed, cap):
            raise RuntimeError(f"gene {gene}: N_g {n} is not the smaller of the cap and "
                               f"the larger size of quartet_sample_bounds")
        q = bounds.n_quartets
        slacks = [_size_slack(ARCHIVE_CELL, float(np.max(bounds.spread)), q, bounds.cell_n, n, cap)]
        for s, r in zip(bounds.spread, bounds.curvature):
            s, r = float(s), float(r)
            if s > 0.0 or r == 0.0:
                target, spread = 2.0 * QUARTET_SECOND_ORDER_TOLERANCE * s, r
            else:
                target = math.sqrt(2.0 * QUARTET_SECOND_ORDER_TOLERANCE * ARCHIVE_CELL / r)
                spread = 1.0
            size = quartet_sample_for_cell(target, q, spread)
            slacks.append(_size_slack(target, spread, q, size, n, cap))
        slack = min(slacks)
        out[gene] = {"chart": int(row), "n": int(n), "n_quartets": int(q),
                     "cell_n": int(bounds.cell_n), "floor_n": int(bounds.floor_n),
                     "slack": _finite(slack)}
        if slack < worst["margin"]:
            worst.update(margin=slack, item=f"N_g of gene {gene}")
    return out, worst


def _margin(kind: str, margin: float, bound, item: str) -> dict:
    """One margin record; a margin not larger than its bound is refused."""
    if bound is not None and not margin > bound:
        raise MarginError(f"{kind}: the margin {margin:.6g} of {item} is not larger than "
                          f"its bound {bound:.6g}, so a port can decide it the other way")
    return {"margin": _finite(margin), "bound": None if bound is None else float(bound),
            "item": item}


def quartet_build_record(trees, labels, taxon_table) -> dict:
    """The quartet framework build of a pool of anchor trees, as ``hifuku
    charts --metric quartet`` makes it, with the bound on two float64
    readings of every value that a port compares and the margin of every
    decision that the build takes on a threshold.

    The trees are on ``taxon_table`` and in the sorted order of ``labels``,
    as hifuku.cli._select_charts takes them.  The record holds:

    - ``labels`` and ``taxa``, the labels of the global taxa;
    - ``k``: k_F (``value``), ``k_bound`` (relative, from
      precision.quartet_scale_constant_error), and for each anchor its sample
      size ``n``, ``s`` and ``c_bar`` with the relative bounds ``s_bound`` and
      ``c_bar_bound``;
    - ``pairs``: for each pair i < j, its shared ``taxa_global``, the sample
      size ``n``, ``dist``, ``qual``, ``baseline``, ``floor`` and ``passes``,
      the bounds ``dist_bound``, ``qual_bound`` and ``floor_bound``, and for
      each tree the number of length groups (``groups``) and the SHA-256 of
      its group labels as int32 little-endian in sample order
      (``groups_digest``).  The floor bound holds only when both readings
      give each tree the same groups;
    - ``triples``: the ``triples`` of the table, ``Q`` of each, ``chosen``
      (rows in order), ``anchors`` and ``genes`` of the assignment,
      ``misfit`` of each gene on each chosen chart with ``misfit_bound``,
      and ``unplaced``, the genes that no chosen chart can place;
    - ``quartet_n``: for each gene, N_g on its chart at the default cell
      (``n``), with ``cell_n`` and ``floor_n`` of quartet_sample_bounds,
      ``n_quartets`` and the relative ``slack`` of the spreads;
    - ``margins``: for each kind of decision, the smallest margin, its bound
      and the item: ``pair_gate`` (|quality - floor| against the sum of their
      bounds), ``triple_quality`` (|Q - q_min| against the bound of Q, for
      the triples whose pairs pass), ``assignment`` (for each gene, the gap
      from its best misfit to another, against the sum of their bounds),
      ``selection_tolerance`` and ``selection_order`` (the reconstruction
      errors of ChartTable.select) and ``sample_size`` (the slack of N_g).
      No function of hifuku.precision bounds the reconstruction error or
      the spreads of N_g, so these three kinds carry no bound.  A kind with
      no decision in the pool is left out.

    Raises
    ------
    MarginError
        If a margin is not larger than its bound.  The message names the
        decision and the item.
    """
    import warnings
    from hifuku.charts import LooseAnchorFrameWarning, assign_genes, chart_table
    from hifuku.metric import QuartetMetric
    from hifuku.params import SelectionParams
    from hifuku.precision import chart_quality_error

    trees, labels = list(trees), list(labels)
    metric = QuartetMetric.from_anchors(trees, labels=labels)
    scale = _scale_record(trees, labels, metric)
    k_bound = scale["k_bound"]
    table = chart_table(trees, labels, metric)
    selection = SelectionParams()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LooseAnchorFrameWarning)
        rows = table.select(tol=selection.tol, q_min=selection.q_min,
                            b_frac_min=selection.b_frac_min)
    replayed, tolerance, order = _selection_margins(table, selection.tol, selection.q_min)
    if replayed.tolist() != rows.tolist():
        raise RuntimeError(f"the replay of the selection chose {replayed.tolist()}, "
                           f"and ChartTable.select chose {rows.tolist()}")
    pairs = _pair_records(table, metric, k_bound)
    margins = {}

    # The pair gate: quality above the floor.
    gate = None
    for p in pairs:
        if p["n"] == 0 or p["floor"] is None:
            continue    # an empty sample or E0 = 0: no reading passes
        margin = abs(p["qual"] - p["floor"])
        bound = p["qual_bound"] + p["floor_bound"]
        item = f"the pair {p['labels'][0]} and {p['labels'][1]}"
        _margin("the pair gate", margin, bound, item)
        if gate is None or margin - bound < gate[0] - gate[1]:
            gate = (margin, bound, item)
    if gate is not None:
        margins["pair_gate"] = _margin("the pair gate", *gate)

    # The triple quality: Q at least q_min, for the triples whose pairs pass.
    bound_of = {tuple(p["pair"]): p["dist_bound"] for p in pairs}
    passes = {tuple(p["pair"]): p["passes"] for p in pairs}
    quality = None
    for row, (a, b, c) in enumerate(table.triples):
        sides = [(a, b), (a, c), (b, c)]
        if not all(passes[s] for s in sides):
            continue
        item = f"the triple {'+'.join(table.labels[i] for i in (a, b, c))}"
        try:
            bound = chart_quality_error(float(table.Q[row]), [table.D[s] for s in sides],
                                        [bound_of[s] for s in sides])
        except ValueError as error:
            raise MarginError(f"the triple quality: {item}: {error}") from error
        if not np.isfinite(table.Q[row]):
            continue
        margin = abs(float(table.Q[row]) - selection.q_min)
        _margin("the triple quality", margin, bound, item)
        if quality is None or margin - bound < quality[0] - quality[1]:
            quality = (margin, bound, item)
    if quality is not None:
        margins["triple_quality"] = _margin("the triple quality", *quality)

    # The assignment: each gene on the chart of its least misfit.
    measured, misfit_bound = _misfit_records(table, rows, k_bound)
    unplaced = [gene for g, gene in enumerate(table.genes) if np.all(np.isnan(measured[g]))]
    anchors, genes = ([], []) if unplaced else assign_genes(table, rows, measured=measured)
    assignment = None
    for g, gene in enumerate(table.genes):
        finite = np.flatnonzero(np.isfinite(measured[g]))
        if finite.size < 2:
            continue
        best = finite[np.argmin(measured[g, finite])]
        for other in finite:
            if other == best:
                continue
            margin = float(measured[g, other] - measured[g, best])
            bound = float(misfit_bound[g, other] + misfit_bound[g, best])
            item = (f"gene {gene} on row {int(rows[best])} before row {int(rows[other])}")
            _margin("the assignment", margin, bound, item)
            if assignment is None or margin - bound < assignment[0] - assignment[1]:
                assignment = (margin, bound, item)
    if assignment is not None:
        margins["assignment"] = _margin("the assignment", *assignment)
    margins["selection_tolerance"] = _margin("the selection tolerance", tolerance["margin"],
                                             None, str(tolerance["item"]))
    margins["selection_order"] = _margin("the selection order", order["margin"], None,
                                         str(order["item"]))

    # N_g of each gene on the chart that the assignment gives it.
    chart_of = {}
    for (names, anchor) in zip(genes, anchors):
        row = next(int(r) for r in rows
                   if tuple(table.labels[i] for i in table.triples[r]) == tuple(anchor))
        for gene in names:
            chart_of[gene] = row
    quartet_n, size = _sample_size_record(table, rows, chart_of, taxon_table)
    margins["sample_size"] = _margin("the sample size", size["margin"], None, str(size["item"]))

    def finite(matrix):
        return [[_finite(x) for x in line] for line in np.atleast_2d(matrix)]

    return {
        "labels": labels, "taxa": list(taxon_table.labels), "k": scale, "pairs": pairs,
        "triples": {"triples": table.triples.tolist(),
                    "Q": [_finite(q) for q in table.Q],
                    "chosen": [int(r) for r in rows],
                    "anchors": [list(a) for a in anchors], "genes": genes,
                    "misfit": finite(measured), "misfit_bound": finite(misfit_bound),
                    "unplaced": unplaced},
        "quartet_n": quartet_n, "margins": margins,
    }


def quartet_build_fixture(dataset: str) -> dict:
    """:func:`quartet_build_record` of the alignments of ``dataset``, with
    the trees that ``hifuku charts --metric quartet`` builds from them."""
    from hifuku.cli import _labels_for, _load_pool
    from hifuku.constants import MIN_TAXON_OCCUPANCY

    folder, pattern, model = DATASETS[dataset]
    paths = sorted(folder.glob(pattern))
    pairs = sorted(zip(_labels_for(paths, "stems"), paths), key=lambda pair: pair[0])
    labels = [label for label, _path in pairs]
    taxon_table, trees, _model = _load_pool([p for _l, p in pairs], labels, model,
                                            min_occupancy=MIN_TAXON_OCCUPANCY)
    return {"dataset": dataset, **quartet_build_record(trees, labels, taxon_table)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--app", type=Path, default=ROOT / "docs" / "app" / "data")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "web" / "fixtures")
    args = parser.parse_args(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _dump(args.app / "probe.json", probe())
        _dump(args.app / "profile.json", profile_probes())
        _dump(args.app / "bench.json", bench_kernels())
        write_examples(args.app)
        frameworks = args.fixtures / "frameworks"
        exported = {dataset: export_dataset(dataset, frameworks, "branch_score")
                    for dataset in DATASETS}
        quartet = {fixture: export_dataset(dataset, frameworks, "quartet", fixture)
                   for fixture, dataset in QUARTET_FRAMEWORKS.items()}
        kernels = shared_kernels({d: e[0] for d, e in exported.items()})
        for fixture, (by_variant, _recorded) in quartet.items():
            add_kernels(kernels, by_variant, fixture)
        for name, k in kernels.items():
            _dump(args.app / f"kernels-{name}.json", k)
        _dump(args.fixtures / "setup.json", {d: e[1] for d, e in exported.items()})
        # The setups and the anchor distances on the placement taxa of each
        # gene of the quartet frameworks, the anchor distances of the chart
        # search of the first framework's chart, and one pass of that
        # framework.
        dataset = next(iter(QUARTET_FRAMEWORKS.values()))
        chart = framework_for(dataset, "quartet")[0].charts[0].triangle
        _dump(args.fixtures / "quartet.json",
              {"setup": {fixture: e[1] for fixture, e in quartet.items()},
               "chart": triangle_record(chart), "pass": quartet_pass(dataset)})
        pairs, layers = quartet_fixtures(dataset)
        _dump(args.fixtures / "quartet_pairs.json", pairs)
        _dump(args.fixtures / "quartet_layers.json", layers)
        # The quartet framework build of the example's alignments, which the
        # page's quartet build is compared with.
        _dump(args.fixtures / "quartet_build.json", quartet_build_fixture(dataset))
        _dump(args.app / "defaults.json", defaults_file(frameworks))
        synthetic = json.loads((frameworks / "synthetic_2d.json").read_text())
        _dump(args.fixtures / "params.json", params_fixture(synthetic["requested"]))
        constants = synthetic["constants"]
        # The charts of the exported datasets, and two thin triangles whose
        # determinants cancel.
        vertex_sets = {dataset: chart_vertices(dataset) for dataset in DATASETS}
        vertex_sets.update({"thin": [[0.0, 0.0], [0.6180339887, 0.0], [0.31, 0.000123]],
                            "thinner": [[0.0, 0.0], [2.5, 0.0], [1.2499, 2.0e-6]]})
        _dump(args.fixtures / "host_math.json", host_math_fixture(vertex_sets, DATASETS))
        _dump(args.fixtures / "landscape.json", landscape_fixture(constants))
        _dump(args.fixtures / "wendland.json", wendland_fixture())
        _dump(args.fixtures / "halt.json", halt_fixture())
        _dump(args.fixtures / "archives.json", archives_fixture())
        for name, value in gpu_fixtures().items():
            _dump(args.fixtures / f"{name}.json", value)
    print(f"wrote {args.app} and {args.fixtures}")


if __name__ == "__main__":
    main()
