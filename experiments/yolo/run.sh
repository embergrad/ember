#!/usr/bin/env bash
# One matched triplet with fresh caches and Spark telemetry.
set -euo pipefail
cd "$(dirname "$0")"
: "${SPARK_ROOT:?set SPARK_ROOT to the Spark checkout}"
out=${1:?pass a fresh output directory}
mkdir "$out"
out=$(cd "$out" && pwd)
python -B train.py --export-init "$out/initial.npz"
export TORCHINDUCTOR_CACHE_DIR="$out/inductor" TRITON_CACHE_DIR="$out/triton"
export TORCHINDUCTOR_COMPILE_THREADS=3
options=(--optimizer "${OPTIMIZER:-SGD}")
if [[ -n ${LR:-} ]]; then options+=(--lr "$LR"); fi
for mode in ember torch-eager torch-compiled-cl; do
  python -B "$SPARK_ROOT/telemetry/sample.py" --count 0 --interval 0.25 > "$out/$mode.gpu.jsonl" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT
  python -B train.py --init "$out/initial.npz" --mode "$mode" --run-dir "$out/$mode" \
    --epochs "${EPOCHS:-25}" "${options[@]}" --held-out
  kill "$sampler"
  wait "$sampler" || true
  trap - EXIT
  mv "$out/$mode.gpu.jsonl" "$out/$mode/gpu.jsonl"
done
python -B compare.py "$out"
