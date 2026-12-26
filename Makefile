# Ember Makefile

MOJO := uv run mojo
BENCHMARKS := uv run --no-project --python 3.12 --with numpy python benchmarks/cli.py
RESULTS ?= build/results
.PHONY: benchmark-list benchmark-verify
SOURCES := ember test experiments examples benchmarks
BATCH ?= 1
# Mojo 1.3.0 warns about the 1.2-compatible calls and closure captures that the
# alpha keeps unchanged so its measurements stand. The docs build tolerates only
# these warnings; docstring and every other warning still fail it.
MOJO_DOC_TOLERATED := is deprecated, use |warning: Use `[^`]*` instead|has AnyOrigin, which the closure does not track
.PHONY: test-benchmarks bench-inference visualize clean-build clean-cache clean-docs

.PHONY: help test test-python test-python-optim test-install wheel release changelog hooks list-tests run bench bench-gpu mnist-data mnist sd19-data sd19 fused docs-api docs docs-serve format clean

help:
	@echo "Ember Build System"
	@echo "=========================="
	@echo "Available targets:"
	@echo "  benchmark-list   - List GPU suite cases and stable IDs"
	@echo "  benchmark-verify - Check coverage in RESULTS=build/results"
	@echo "  test        - Run all Mojo tests"
	@echo "  test-python - Build the ember-mojo wheel and test it in a clean environment"
	@echo "  test-python-optim - Test the wheel with the optimizer fault-injection build"
	@echo "  wheel       - Build the ember-mojo wheel and sdist into dist/"
	@echo "  release     - Commit and tag a release (asks for the version; or VERSION=0.3.0)"
	@echo "  changelog   - Rewrite CHANGELOG.md from the git history"
	@echo "  hooks       - Use the git hooks in scripts/hooks (pre-push checks)"
	@echo "  list-tests  - List available test files"
	@echo "  run         - Run the Mojo quickstart"
	@echo "  visualize   - Write the SD19 tape under build/examples"
	@echo "  bench       - Run the GFLOP/s benchmark and plot it"
	@echo "  bench-gpu   - Run the GFLOP/s benchmark on the GPU and plot it"
	@echo "  mnist-data  - Download MNIST into data/mnist/"
	@echo "  mnist       - Train the MNIST MLP example"
	@echo "  sd19-data   - Download NIST SD19 (~1 GB) and sample 128x128 digits"
	@echo "  sd19        - Train the SD19 digits MLP (large matmuls)"
	@echo "  fused       - Time long formulas as operators and as one map call"
	@echo "  docs        - Build the documentation site into site/"
	@echo "  docs-serve  - Serve the documentation at http://127.0.0.1:8000"
	@echo "  format      - Format Mojo and Python sources"
	@echo "  clean       - Clean local caches, docs and generated outputs"
	@echo "  clean-build / clean-docs / clean-cache - Clean selected outputs"
	@echo "  test-benchmarks - Check benchmark tools and report validation"
	@echo "  bench-inference - Measure CNN inference with BATCH=1 by default"

test-benchmarks:
	@PYTHONPATH=benchmarks:benchmarks/tuning uv run --no-project --python 3.12 --with numpy python -m unittest discover -s test/benchmarks

test:
	@echo "Running Mojo Test Suite..."
	@cd test && uv run python3 run.py

wheel:
	@uv build --out-dir dist

# Installs the newest built wheel into a temporary environment, so the tests
# see the package exactly as pip users get it. test/python/conftest.py gates
# skips: set EMBER_REQUIRE_GPU=1 and EMBER_REQUIRE_TORCH=1 to require them.
PYTHON_TEST_DEPS := --with pytest --with torch==2.15.0 --with 'onnxruntime>=1.20' --with onnxscript

test-python: wheel
	@EMBER_REQUIRE_ONNX=1 uv run --isolated --no-project \
		--with "ember-mojo[onnx] @ file://$$(realpath $$(ls -t dist/*.whl | head -1))" \
		$(PYTHON_TEST_DEPS) python -m pytest -q -rs test/python

# Runs the Python suite against the wheel's sources with the native module
# built with -D EMBER_OPTIM_TEST=1, so the fault-injection tests run. Pair it
# with `EMBER_OPTIM_TEST=1 make test` for the native suites.
test-python-optim: wheel
	@set -e; stage=$$(mktemp -d); wheel=$$(realpath "$$(ls -t dist/*.whl | head -1)"); \
	uv run python -m zipfile -e "$$wheel" "$$stage"; \
	uv run mojo build "$$stage/ember/_ext.mojo" --emit shared-lib -I "$$stage" \
		-D EMBER_OPTIM_TEST=1 -o "$$stage/ember/_ext.so"; \
	status=0; cd "$$stage"; EMBER_OPTIM_TEST=1 EMBER_REQUIRE_ONNX=1 uv run --isolated --no-project \
		--with "ember-mojo[onnx] @ file://$$wheel" $(PYTHON_TEST_DEPS) python -m pytest -q -rs "$(CURDIR)/test/python" \
		|| status=$$?; rm -rf "$$stage"; exit $$status

# Checks on fresh installs that Ember finds the GPU after a first import without
# one. Needs a GPU and a normal user, because root skips the read-only tests.
# Compiles Ember about seven times. Run it before a release
# and after each change of the Mojo version.
test-install: wheel
	@EMBER_WHEEL=$$(realpath "$$(ls -t dist/*.whl | head -1)") uv run --isolated --no-project \
		--with pytest python -m pytest -q -s -rs test/install

# Makes the commit and the tag v$(VERSION). It does not push. Without
# VERSION it asks for the version interactively.
release:
	@python3 scripts/release.py $(VERSION) $(if $(DRY_RUN),--dry-run,)

changelog:
	@uv run python scripts/release.py --changelog

# Points git at scripts/hooks, so the pre-push checks run.
hooks:
	@git config core.hooksPath scripts/hooks
	@echo "git now uses the hooks in scripts/hooks"

list-tests:
	@cd test && uv run python3 run.py --list

run:
	@$(MOJO) run -I . examples/quickstart.mojo

visualize:
	@mkdir -p build/examples
	@$(MOJO) run -I . examples/visualize.mojo build/examples

benchmark-list:
	@$(BENCHMARKS) list $(if $(SECTION),--section $(SECTION))

benchmark-verify:
	@$(BENCHMARKS) verify --results "$(RESULTS)" $(if $(SECTION),--section $(SECTION)) $(if $(RUN),--run $(RUN)) $(if $(EPOCHS),--epochs $(EPOCHS))

bench:
	@mkdir -p build/benchmarks
	@$(MOJO) run -I . benchmarks/matmul/cpu.mojo

bench-gpu:
	@mkdir -p build/benchmarks
	@$(MOJO) run -I . benchmarks/matmul/gpu.mojo

bench-inference:
	@$(MOJO) run -I . -D BATCH=$(BATCH) benchmarks/inference/cnn.mojo

mnist-data:
	@uv run python experiments/mnist/download.py

mnist:
	@$(MOJO) run -I . experiments/mnist/train.mojo

sd19-data:
	@uv run python experiments/sd19/download.py

sd19:
	@$(MOJO) run -I . experiments/sd19/train.mojo

fused:
	@$(MOJO) run -I . benchmarks/fused/fused.mojo

docs-api:
	@mkdir -p build
	@$(MOJO) doc --diagnose-missing-doc-strings -o build/ember.json ember > build/mojo-doc.log 2>&1 || { cat build/mojo-doc.log; exit 1; }
	@grep 'warning:' build/mojo-doc.log | grep -vE '$(MOJO_DOC_TOLERATED)' > build/mojo-doc.warnings || true
	@if [ -s build/mojo-doc.warnings ]; then cat build/mojo-doc.warnings; exit 1; fi
	@uv run python scripts/docs/gen_bindings.py build/ember.json docs/python-bindings.md --check
	@PYTHONPATH=scripts/docs uv run python -m unittest discover -s test/docs
	@uv run python scripts/docs/gen_api.py build/ember.json docs/reference
	@uv run python scripts/gen_map_outputs.py --check
	@uv run python benchmarks/tuning/profiles.py --check
	@uv run python benchmarks/gpu_submission.py --check-site
	@$(MAKE) test-benchmarks

docs: docs-api
	@EMBER_VERSION=$$(uv version --short) uv run --group docs zensical build --strict

docs-serve: docs-api
	@EMBER_VERSION=$$(uv version --short) uv run --group docs zensical serve

format:
	@$(MOJO) format $(SOURCES)
	@uv run ruff format .

# Keep downloaded datasets, benchmark evidence and environments intact.
clean: clean-cache clean-build clean-docs

clean-cache:
	rm -rf .pytest_cache .ruff_cache __pycache__
	find ember python benchmarks experiments test scripts docs examples -type d \
		\( -name __pycache__ -o -name __mojocache__ \) -prune -exec rm -rf {} +

clean-build:
	rm -f build/ember.json build/benchmarks/matmul_cpu.svg build/benchmarks/matmul_gpu.svg
	rm -f build/examples/tape.dot build/examples/tape.json

clean-docs:
	rm -rf site
	rm -f docs/python-bindings.md
	find docs/reference -name '*.md' -exec grep -l '^<!-- Generated by scripts/docs/' {} + | xargs -r rm -f
