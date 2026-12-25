# The files that Hifuku's scripts generate, and the checks before a commit.
# Run `make` or `make help` for the list of targets.
#
# The copies and the fixtures take less than a second to write, so their
# targets always run.  The browser export takes minutes, so it runs again
# only when a file it reads is newer than its last run.  The tests that each
# generated file is current stay the gate; make only saves the work of
# remembering which script to run.
#
# The file is written for GNU make 3.81 and later, the version that macOS
# ships.

PYTHON      ?= python
PYTEST_ARGS ?= -q
SITE        ?= site
SMOKE_ARGS  ?= --software

# What the browser export reads: the package, the export script and the
# alignments of the exported studies (scripts/web_export.py, DATASETS).
EXPORT_INPUTS := scripts/web_export.py \
  $(shell find src/hifuku -name '*.py' -o -name '*.wgsl') \
  $(shell find studies/synthetic-2d/results_alignments studies/ncldv-markers/results_core -type f 2>/dev/null)
EXPORT_STAMP := docs/app/data/.exported

.DEFAULT_GOAL := help
.PHONY: help sync bundle fixtures export export-key clean docs serve test-py test-datasets test-web smoke check refs

help: ## List the targets.
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*## "}; {printf "  %-14s %s\n", $$1, $$2}'

# -- generated files ---------------------------------------------------------

sync: ## Copy widgets/ and packages/ into docs/app, where the site serves them.
	$(PYTHON) scripts/sync_widgets.py
	$(PYTHON) scripts/sync_packages.py

bundle: web/node_modules ## Bundle the browser application's workers into docs/app/bundles (needs Node).
	node web/bundle.mjs

fixtures: ## Write the conformance fixtures of @hifuku/exact and @hifuku/phylo.
	$(PYTHON) scripts/exact_conformance.py
	$(PYTHON) scripts/phylo_conformance.py

export: $(EXPORT_STAMP) ## Write the browser export (docs/app/data, web/fixtures), if it is out of date.

$(EXPORT_STAMP): $(EXPORT_INPUTS)
	$(PYTHON) scripts/web_export.py
	@touch $@

# The CI workflows key their cache of the export on this hash, so the cache
# and the stamp above follow the same files.  Of src/hifuku/_version.py, the
# hash covers only the release part of the version, not the commit that
# hatch-vcs writes into it: the export records only the release part.
export-key: ## Print a hash of the names and contents of the files the export reads.
	@$(PYTHON) scripts/export_key.py $(EXPORT_INPUTS)

# Every output of sync, bundle, fixtures, export and docs.  A file that the
# scripts no longer write survives in these folders until they are removed,
# and a test that reads it passes here but fails on a fresh checkout.  The
# copies, the bundle and the conformance fixtures are committed; sync, bundle
# and fixtures write them again with the same bytes, and the test targets run
# them.  references/refs.bib (refs, which needs the network and is edited by
# hand) and web/node_modules (the installed dependencies) stay.
clean: ## Remove every generated file: copies, bundle, conformance fixtures, export, site/.
	rm -rf docs/app/lib docs/app/widgets docs/app/bundles packages/exact/conformance packages/phylo/conformance
	rm -rf docs/app/data web/fixtures site

refs: ## Fetch references/refs.bib from Crossref (needs HIFUKU_CROSSREF_MAILTO). Run by hand only.
	scripts/build_refs.sh

# -- the site ----------------------------------------------------------------

docs: sync bundle export ## Build the documentation site with --strict, into site/ (or SITE=...).
	mkdocs build --strict -d $(SITE)

serve: sync bundle export ## Serve the documentation at localhost:8000, rebuilt on each change.
	mkdocs serve

# -- checks ------------------------------------------------------------------

test-py: sync fixtures ## Run the Python tests (extra arguments: PYTEST_ARGS).
	$(PYTHON) -m pytest $(PYTEST_ARGS)

test-datasets: ## Run the tests of the example data.
	$(PYTHON) -m pytest -q --datasets -m datasets

web/node_modules: web/package-lock.json
	cd web && npm ci
	@touch $@

test-web: sync bundle fixtures export web/node_modules ## Check the JavaScript types and run the browser tests.
	cd web && npm run check
	cd web && npm test

smoke: docs web/node_modules ## Run the application in a headless browser against the built site.
	node web/smoke.mjs $(SITE) $(SMOKE_ARGS)

check: test-py test-web smoke ## Every check before a commit: Python, browser and smoke tests.
