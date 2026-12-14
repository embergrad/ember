# Ember Makefile

MOJO := uv run mojo
BENCHMARKS := uv run --no-project --python 3.12 --with numpy python experiments/benchmarks.py
RESULTS ?= build/results
.PHONY: benchmark-list benchmark-verify
SOURCES := ember test experiments docs/snippets main.mojo benchmark_matmul.mojo benchmark_matmul_gpu.mojo

.PHONY: help test test-python wheel release changelog hooks list-tests run bench bench-gpu mnist-data mnist sd19-data sd19 fused docs-api docs docs-serve format clean

help:
	@echo "Ember Build System"
	@echo "=========================="
	@echo "Available targets:"
	@echo "  benchmark-list   - List GPU suite cases and stable IDs"
	@echo "  benchmark-verify - Check coverage in RESULTS=build/results"
	@echo "  test        - Run all Mojo tests"
	@echo "  test-python - Build the ember-mojo wheel and test it in a clean environment"
	@echo "  wheel       - Build the ember-mojo wheel and sdist into dist/"
	@echo "  release     - Commit and tag a release (asks for the version; or VERSION=0.3.0)"
	@echo "  changelog   - Rewrite CHANGELOG.md from the git history"
	@echo "  hooks       - Use the git hooks in scripts/hooks (pre-push checks)"
	@echo "  list-tests  - List available test files"
	@echo "  run        - Run main.mojo (matmul timings + Linear demo)"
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
	@echo "  clean       - Clean build artifacts"

test:
	@echo "Running Mojo Test Suite..."
	@cd test && uv run python3 run.py

wheel:
	@uv build --out-dir dist

# Installs the newest built wheel into a temporary environment, so the tests
# see the package exactly as pip users get it.
test-python: wheel
	@uv run --isolated --no-project --with "$$(ls -t dist/*.whl | head -1)" \
		--with pytest python -m pytest -q test/python

# Makes the commit and the tag v$(VERSION). It does not push. Without
# VERSION it asks for the version interactively, like ./version.sh.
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
	@$(MOJO) run -I . main.mojo

benchmark-list:
	@$(BENCHMARKS) list $(if $(SECTION),--section $(SECTION))

benchmark-verify:
	@$(BENCHMARKS) verify --results "$(RESULTS)" $(if $(SECTION),--section $(SECTION)) $(if $(RUN),--run $(RUN)) $(if $(EPOCHS),--epochs $(EPOCHS))

bench:
	@$(MOJO) run -I . benchmark_matmul.mojo

bench-gpu:
	@$(MOJO) run -I . benchmark_matmul_gpu.mojo

mnist-data:
	@uv run python experiments/mnist/download.py

mnist:
	@$(MOJO) run -I . experiments/mnist/train.mojo

sd19-data:
	@uv run python experiments/sd19/download.py

sd19:
	@$(MOJO) run -I . experiments/sd19/train.mojo

fused:
	@$(MOJO) run -I . experiments/fused/fused.mojo

docs-api:
	@mkdir -p build
	@$(MOJO) doc --diagnose-missing-doc-strings -Werror -o build/ember.json ember
	@uv run python docs/gen_api.py build/ember.json docs/reference
	@uv run python docs/gen_bindings.py build/ember.json docs/python-bindings.md --check
	@uv run python docs/gen_python_api.py python/ember docs/reference/python.md --check
	@uv run python scripts/gen_map_outputs.py --check
	@uv run python experiments/tuning/profiles.py --check
	@uv run python -m unittest discover -s experiments/tuning

docs: docs-api
	@uv run --group docs mkdocs build --strict

docs-serve: docs-api
	@uv run --group docs mkdocs serve

format:
	@$(MOJO) format $(SOURCES)
	@uv run ruff format .

clean:
	@find . -name "*.pyc" -delete
	@find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	@find . -name "temp_*_test.mojo" -delete 2>/dev/null || true
	@echo "Clean complete"
