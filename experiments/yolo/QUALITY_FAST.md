# Faster inference on the 128 px detector

Max pooling selects the largest value in a window. ReLU preserves ordering,
so for finite values `max(ReLU(x)) = ReLU(max(x))`. The [quality model](quality_model.py)
now applies ReLU after each of its four 2×2 max pools during inference. That
reduces the number of elements processed by each of those ReLUs by 75%.
Training keeps the original order because tied activations affect backward
routing. The original model and its checkpoints are unchanged.

Use `Inference(..., pool_first=False)` for the previous order. The
[historical comparison](quality_inference.py) sets this explicitly. The
[matched benchmark](quality_fast.py) also uses Ember's two-slot
`BatchPipeline` to upload the next batch during the current batch's graph
execution. The pipeline is optional. It improves throughput when multiple
batches are ready and adds pinned host storage and a second captured graph.

## Validation measurements

Images per second on the same RTX 5060 Ti and software as the
[quality runs](QUALITY.md). Each row uses one fixed checkpoint. The two
B128 measurements came from separate processes. “Original” refers to the
25-epoch Adam model and “Improved” to the full 128 px training selection.

| Batch / run | Model | Original order, sync | Pool first, sync | Original order, pipeline | Pool first, pipeline |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 / 1 | Original | 32,808 | 39,053 | 48,446 | 52,778 |
| 128 / 1 | Improved | 29,394 | 33,417 | 42,611 | 49,698 |
| 128 / 2 | Original | 33,980 | 39,374 | 51,792 | 53,541 |
| 128 / 2 | Improved | 30,000 | 34,829 | 45,247 | 50,975 |
| 64 | Original | 35,464 | 39,701 | 56,893 | 57,297 |
| 64 | Improved | 31,606 | 34,699 | 49,069 | 55,735 |

For the improved checkpoint, pooling first raised synchronous B128
throughput by 14–16%. This recovered the earlier original-order synchronous
speed within the observed variation. With pooling first and double buffering
on **both** checkpoints, the improved detector remained 4.8–5.8% slower at
B128. It still executes three normalization layers.

Each pass processes the same 1,024 validation images, already resized and
normalized in a contiguous FP32 NCHW host array. The timer includes copying
into pinned slots when used, transfers, BF16 graph replay and returning
all FP32 logits to host memory. It excludes image decoding, graph setup,
allocation of the persistent slots, output validation and box postprocessing.
The measurement covers a full sequence including pipeline fill and drain.
It does not measure single-image latency.

The script shuffles all eight variants with a deterministic seed each pass,
discards two warmup passes and divides 12,288 images by the total time for
the next twelve passes per variant. Every pass checks all finite output
logits byte-for-byte against the corresponding synchronous original-order
reference at the same batch size. The original checkpoint reference uses
the original model code. The comparison also checks that checkpoint state
did not change.

## Reproduce

From `experiments/yolo`, use the checkpoint paths from the
[quality trials](QUALITY.md#reproduce-the-trials). Only validation data is read.

```bash
for b in 64 128 128; do
  OPENBLAS_NUM_THREADS=1 python quality_fast.py "$r/sync/final.npz" \
    "$r/full128/best.npz" --batch "$b"
done
```

For a loaded GPU quality model and a sequence of FP32 NCHW images:

```python
from quality_fast import pipeline, stage

with pipeline(model, batch=128) as pipe:
    pipe.prepare(len(images))
    for _, logits in pipe.run(images, stage):
        consume(logits)
```

Use the ordinary [prediction command](QUALITY_GUIDE.md) for individual images.
