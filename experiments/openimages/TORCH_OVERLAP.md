# OI-20 image transfer overlap

On one RTX 5060 Ti under WSL2, **all 31 prefetched image uploads in each
pipeline overlapped the preceding batch's graph**. None overlapped in
the synchronous traces. Each pipeline reduced the untraced time per
training step by roughly 3 ms in this short window. The change combines
pinning, host staging, transfer duration, layout handling and overlap.
Overlap alone cannot account for all of it.

## Local results

These are milliseconds per full batch, averaged over 32 batches in each
process. Wall time comes from an untraced control. Every other column
comes from a separate trace. The graph column measures the union of
kernel intervals belonging to CUDA graphs. The all-kernels column includes
direct launches, such as copies, casts and eager SGD. Image H2D covers
only the 24 MiB image. D2D is the union of CUPTI device-to-device copies.
Intervals can overlap, so the columns are not additive.

| Backend | Upload | Wall | All kernels | Graph | Image H2D | D2D | Image overlap | Eligible overlap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ember graph | Sync | 7.357 | 3.685 | 3.685 | 1.762 | 0 | 0 | 0% |
| Ember graph | Pipeline | 4.346 | 4.301 | 4.301 | 0.880 | 0 | 0.841 | 98.65% |
| PyTorch CUDA graph | Sync | 13.864 | 10.490 | 10.489 | 1.372 | 0 | 0 | 0% |
| PyTorch CUDA graph | Pipeline | 10.732 | 10.572 | 10.571 | 0.877 | 0 | 0.849 | 99.99% |
| PyTorch compiled CL | Sync | 12.933 | 8.697 | 8.531 | 1.523 | 0.109 | 0 | 0% |
| PyTorch compiled CL | Pipeline | 9.816 | 9.215 | 9.031 | 0.882 | 0.163 | 0.851 | 99.57% |

We used the [optimized Ember extensions](SEED_PARITY.md) with SHA-256
prefixes `bdb4d9a154e2` and `8f577bc3d73b`, Mojo 1.2.0 and PyTorch
2.15.0+cu132. The manual PyTorch CUDA graph uses NCHW and includes SGD.
Compiled CL means `reduce-overhead-cl` with channels-last device buffers.
All four compiled processes reported one unique Dynamo graph, zero graph
breaks and zero CUDA graph skips. The compiled traces contained two CUDA
graph IDs for the forward and backward passes. Host images were NCHW
in all configurations.

Across control and traced runs, synchronous and pipelined uploads gave
identical warm and final parameter hashes, window losses, accuracies
and confusion matrices **within each backend and mode**. There was one
control and one trace per configuration. These timings do not estimate
run-to-run variation or include compilation and full-epoch costs.

### Channels-last conversion and labels

The compiled path launched a direct GPU copy kernel between each image
upload and its label upload on the same stream. This NCHW to channels-last
conversion cost 0.109 ms synchronously and 0.150 ms with the pipeline.
Of the latter, just 0.019 ms per batch overlapped graph kernels. The
conversion is separate from the H2D image bytes and the four D2D copies
per batch recorded by CUPTI. Most of the conversion remained visible in
the trace. We cannot infer its exact wall-time impact from intervals.

Ember transferred 512 bytes of int32 labels per batch. PyTorch transferred
1,024 bytes of int64 labels synchronously or 512 bytes of int32 labels
followed by a device cast on the pipeline stream. No image upload
overlapped any measured device-to-host read. Both metric reads together
took about 0.003 ms of device copy time per batch. This excludes any host
wait for preceding work.

Spark reported zero drops and no collector errors. The synchronous and
pipelined traces respectively recorded 2,528 and 2,528 kernels for Ember,
3,200 and 3,232 for PyTorch CUDA graph, and 2,304 and 2,336 for compiled
CL. Each trace contained 128 copies except compiled CL, which had 256.

## What the probe measures

The [probe](profile_overlap.py) takes the same 80 full batches from
epoch one for every run. It uses seed 42, exported Ember initialization,
128 × 128 RGB crops, batch 128, BF16, plain SGD and learning rate 0.01.
After 48 updates it drains the device and hashes the warm parameters.
It then starts a new 32-batch window. The first upload fills an empty
slot, leaving 31 opportunities to prefetch. Each control process times
the whole window including loading, staging, updates and synchronized
metrics. Compilation, initialization and the parameter hashes are outside
that interval. Each separate Spark process collects CUPTI kernels and
memcpy activity. We use only the controls for wall time.

The overlap numerator is the intersection of 24 MiB FP32 image H2D
copies with the **previous batch's CUDA graph kernels**. The denominator
is the summed image transfer time after the first upload. Before
intersecting, the analyzer merges overlapping kernel intervals. A
blocking 10 KiB scores read closes each update. Graph work must fall
between the preceding update's boundaries to count toward overlap.
The analyzer rejects intersections outside that window. This prevents
an image's own layout conversion from being counted as hidden upload
time. It also excludes labels, direct kernels, copy-stream work,
device copies and metric reads from the overlap numerator. Direct SGD
in the compiled PyTorch path is therefore excluded. A small gap with
no graph kernels does not by itself establish GPU idleness.

## Reproduce locally

Use the [prepared OI-20 dataset](README.md), the [two optimized Ember
builds](OPTIMIZATION_RESULTS.md), and a matching PyTorch installation.
Set `SPARK_ROOT` to a Spark checkout with the native collector built
with memcpy support. Set `DEFAULT` and `PIPELINE` to the two Python
package roots containing `ember/_ext.so`. Set `INIT` to the initial
parameter archive exported with `torch_train.py --export-init`. Run
from the archived trainer directory created in the
[matched run instructions](TORCH_PIPELINE.md#reproduction) with a fresh
destination and no competing GPU jobs. For current
[BatchPipeline](PIPELINE.md) diagnostics, use this checkout's script and
point both variables at the same current Ember package root.

```bash
set -e
out=~/dev/data/openimages/runs
cache=$(mktemp -d)
export TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=3 TORCH_LOGS=cudagraphs
for mode in ember cuda-graph reduce-overhead-cl; do
  for upload in sync pipe; do
    unset PYTHONPATH
    flags=()
    if [[ $upload == pipe ]]; then flags+=(--pipeline); fi
    if [[ $mode == ember ]]; then
      if [[ $upload == pipe ]]; then export PYTHONPATH="$PIPELINE"
      else export PYTHONPATH="$DEFAULT"; fi
    fi
    for method in control trace; do
      if [[ $method == trace ]]; then flags+=(--spark-lib "$SPARK_ROOT/native/libspark.so"); fi
      python profile_overlap.py --mode "$mode" --init "$INIT" \
        --run-dir "$out/overlap-$mode-$upload-$method-v1" "${flags[@]}"
    done
  done
done
```

Each directory contains `config.json` with run settings, initialization,
order, warm and final parameter hashes, loss, accuracy and confusion.
Trace runs set `SPARK_MEMCPY=1` and retain `trace.jsonl` and `memcpy.jsonl`.
The probe uses one time window for both streams. Prefetch crosses update
boundaries, so the raw trace has no per-operation or per-step labels.
