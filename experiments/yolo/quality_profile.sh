#!/usr/bin/env bash
# Profile an isolated prefix in a separate process from the timing comparison.
set -euo pipefail
cd "$(dirname "$0")"
: "${SPARK_ROOT:?set SPARK_ROOT to the built Spark checkout}"
out=${1:?pass a fresh output directory}
shift
mkdir -p "$(dirname "$out")"
mkdir "$out"
python -B "$SPARK_ROOT/telemetry/sample.py" --count 0 --interval 0.25 > "$out/gpu.jsonl" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
python -B quality_profile.py --spark-lib "$SPARK_ROOT/native/libspark.so" --run-dir "$out" "$@"
