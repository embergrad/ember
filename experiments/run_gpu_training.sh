#!/usr/bin/env bash
# Run from the checkout root with its wheel installed in the active environment.
set -euo pipefail

out=${1:?Usage: bash experiments/run_gpu_training.sh NEW_RESULTS_DIRECTORY [--smoke]}
shift
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD > "$out/revision.txt"
git diff HEAD --stat > "$out/changes.txt"
nvidia-smi > "$out/gpu.txt"
if [[ -n ${EMBER_BENCH_WHEEL:-} && " $* " != *" --smoke "* ]]; then
    python experiments/benchmark_metadata.py "$out" > "$out/metadata.json"
    python -m pytest -q test/python/test_gpu.py --junitxml="$out/gpu-tests.xml" | tee "$out/gpu-tests.log"
    python experiments/gpu_submission.py "$out"
else
    python experiments/benchmark_metadata.py > "$out/metadata.json"
fi
runner=(python -u experiments/train_gpu.py)
if [[ -n ${CASE_TIMEOUT:-} ]]; then
    runner=(timeout -k 10 "$CASE_TIMEOUT" "${runner[@]}")
fi
python -c 'import numpy,sys; print(sys.version, numpy.__version__)' > "$out/versions.txt"
python -c 'import ember; assert ember.gpu_count(); print(ember.__version__, ember.__file__)' >> "$out/versions.txt"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())' >> "$out/versions.txt"

run_case() (
    backend=$1
    mode=$2
    shift 2
    name="$dataset-$model-$precision-$backend-$mode"
    echo "Running $name"
    # Device-wide samples include the CUDA context and caching allocators.
    nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits \
        -lms 200 > "$out/$name.memory.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
    "${runner[@]}" "$dataset" "$model" "$backend" \
        --precision "$precision" --mode "$mode" "$@" \
        2> "$out/$name.stderr" | tee "$out/$name.jsonl" || exit "$?"
    test -s "$out/$name.memory.csv"
)

for dataset in ${DATASETS:-mnist sd19}; do
    for model in ${MODELS:-mlp cnn}; do
        for precision in ${PRECISIONS:-fp32 tf32 bf16}; do
            for mode in ${MODES:-eager graph compile reduce-overhead max-autotune}; do
                for backend in ${BACKENDS:-ember torch}; do
                    if [[ $backend == ember && $mode != eager && $mode != graph ]]; then
                        continue
                    fi
                    run_case "$backend" "$mode" "$@" || {
                        status=$?
                        echo "$dataset-$model-$precision-$backend-$mode $status" >> "$out/failed.txt"
                        if [[ ${KEEP_GOING:-0} != 1 ]]; then exit "$status"; fi
                    }
                done
            done
        done
    done
done
if [[ -f "$out/gpu-tests.xml" ]]; then
    python experiments/gpu_submission.py "$out" --finish
fi
test ! -s "$out/failed.txt"
