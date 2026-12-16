#!/usr/bin/env bash
# Single GPU. Provide a fresh run directory and any quality_train.py flags.
set -euo pipefail
cd "$(dirname "$0")"
: "${SPARK_ROOT:?set SPARK_ROOT to the Spark checkout}"
out=${1:?pass a fresh output directory}
shift
trainer=quality_train.py
if [[ ${1:-} == --torch ]]; then
    trainer=quality_torch_train.py
    shift
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
python -B "$SPARK_ROOT/telemetry/sample.py" --count 0 --interval 0.25 > "$out/gpu.jsonl" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
python -B "$trainer" --with-telemetry --run-dir "$out" "$@"
kill "$sampler"
wait "$sampler" || true
trap - EXIT
