# Resolution, feature pyramids and progressive training

The **160 px checkpoint reached 28.52% test mAP50** after 135 epochs.
The prior 50-epoch detector reached 23.62% on the same test split.
The **128 px checkpoint** was faster in validation inference, with
fewer false positives at matched recall and less small-object recall.

The [earlier dual-head detector](DEPTH.md) found few small objects.
We tested larger input images, a connection between the two detection
heads and geometric augmentation before committing to a longer run.
All experiments use Ember on the same RTX 5060 Ti in WSL2. For the
separate short PyTorch runs see the [framework comparison](QUALITY_TORCH.md).

## Full 135-epoch run

We used all 50,000 training images, a batch size of 64, feature-pyramid
connections, geometric augmentation and the same two-slot upload pipeline
throughout. Each epoch processed 781 full batches and one tail of 16.
The run trained for 100 epochs at 128 px and 35 at 160 px, totaling
6.75 million image presentations and 105,570 Adam updates.

The learning rate started at 0.001 and dropped to 0.0003 at epoch 108
and 0.0001 at epoch 125. Each change of resolution or learning rate
drained the pipeline, preserved the model and optimizer, rebuilt the
captured steps and verified that model state was unchanged by capture.
Validation ran at initialization, epoch 1, every fifth epoch, after the
first higher-resolution epoch and at each rate drop.

We retained the highest validation mAP50 checkpoint within each phase.
Following the [previous decision rule](DEPTH.md#validation), within 0.25
percentage points of the top validation mAP50 we prefer fewer false
positives at 15% recall, then higher small-object recall under a budget
of one false positive per image. All checkpoint and score choices use
the 1,024 validation images.

| Phase | Selected epoch | Validation mAP50 | Small mAP50 | Small hits | FP/image at 15% recall | F1 cutoff |
|---|---:|---:|---:|---:|---:|---:|
| 128 px | 100 | 31.81554% | 1.59% | 70 | 0.249 | 0.93 |
| 160 px | 135 | 32.06745% | 2.12% | 83 | 0.286 | 0.94 |

Validation mAP50 dipped to 29.32% at the resolution change and recovered
to 31.77% by epoch 120. The final difference of **0.25191 percentage
points** just exceeded the 0.25-point selection margin. Extra digits
explain the decision using unrounded scores. One seed and a repeatedly
consulted validation set cannot establish a reliable advantage this small.

| Phase | Training s | Warm train images/s | Batched inference images/s |
|---|---:|---:|---:|
| 128 px | 501.31 | 9,973 | 28,407 |
| 160 px | 256.52 | 6,868 | 17,554 |

On the RTX 5060 Ti under WSL2, the entire run took 773.12 seconds
(12 min 53 s) including startup, validation, checkpointing and graph
changes. Spark measured a whole-device peak of 4,805 MiB. Training rates
exclude the first epoch in each phase. Inference uses synchronized
batches of 64 from FP32 host images through returned FP32 host logits,
excluding image loading and box postprocessing. It includes all validation
batches after initialization. Single-image latency was not measured.

### Frozen test evaluation

Only the selected 160 px model ran on the 1,024 test frames. Restoring
the checkpoint exactly reproduced its validation mAP50. At the score
cutoff of **0.94** selected by validation micro F1, the detector returned
694 true positives and 1,290 false positives. Test precision was 34.98%,
recall 25.69% and F1 29.63%.

| Model | Test mAP50 | Small mAP50 | Small recall at 1 FP/image | FP/image at 15% recall |
|---|---:|---:|---:|---:|
| Previous 50 epochs | 23.62% | 0.50% | 1.77% | 0.410 |
| Progressive 135 epochs | 28.52% | 1.97% | 4.98% | 0.310 |

The last two columns describe points on saved prediction curves.
At one false positive per frame the detector still found only 62 of
1,245 annotated small objects. The longer run changed the architecture,
augmentation, resolution and training schedule together. The measured
gain cannot be attributed to any single change.

## Resolution pilots

The pilot used the first 8,192 training images, 1,024 validation images,
Adam at 0.001, six epochs, BF16 computation and FP32 master parameters.
Each run restarted from seed 42. The detector used the residual block,
two heads, assignment rescue, brightness jitter and horizontal flips.
Validation ran at initialization and after epochs 1, 2, 4 and 6.
All five runs peaked at epoch 6.

| Input | Batch | Validation mAP50 | Small mAP50 | Small hits | Warm train images/s | Sampled peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| 128 | 16 | 9.02% | 0.073% | 2 | 7,468 | 3,528 |
| 256 | 16 | 3.75% | 0.046% | 1 | 3,657 | 4,044 |
| 320 | 16 | 2.75% | 0.069% | 2 | 2,350 | 4,350 |
| 256 | 8 | 4.30% | 0.061% | 1 | 2,863 | 3,746 |
| 448 | 8 | 2.27% | 0.040% | 0 | 1,164 | 4,311 |

Small hits count true positives among 1,260 validation boxes occupying
less than 4% of an image, at a budget of one false positive per image.
The [metric definitions](QUALITY_GUIDE.md#cross-scale-assignment-and-diagnostics)
include how score ties and larger boxes are handled. We report counts
because a single detection changes small-object recall by 0.079 points.

At 448 px a batch of 8 keeps the RGB convolution within the
[measured specialization](../../benchmarks/tuning/RGB.md). Compare
within a batch size since batch 8 gets twice as many updates per epoch.
All shapes fit comfortably. Larger frames increased training time and
did not outperform smaller inputs in these short runs. This leaves open
whether training longer at high resolution would help.

## Head connection and geometric augmentation

With `--pyramid` the detector projects the final stride-16 features from
96 to 64 channels with a 1×1 convolution, repeats each position in a
2×2 square and adds the result to the stride-8 features before the
small-object head. Both branches receive gradients. The checkpoint records
the feature-pyramid setting. Existing checkpoints default to independent heads.

The [crop transform](QUALITY_GUIDE.md#higher-resolutions-and-crop-augmentation)
changes images and boxes together. We tested the following variants with
the same six-epoch protocol.

| Input | Batch | Pyramid | Crop | mAP50 | Small mAP50 | Small hits | Warm images/s |
|---|---:|---|---|---:|---:|---:|---:|
| 128 | 16 | Yes | No | 7.83% | 0.124% | 11 | 7,902 |
| 256 | 16 | Yes | No | 4.04% | 0.206% | 12 | 3,544 |
| 128 | 16 | No | Yes | 8.75% | 0.072% | 5 | 7,317 |
| 128 | 16 | Yes | Yes | 8.73% | 0.075% | 7 | 7,545 |
| 128 | 64 | Yes | Yes | 5.85% | 0.030% | 1 | 10,057 |
| 256 | 32 | Yes | Yes | 4.24% | 0.215% | 12 | 2,850 |

The pyramid increased the small-object hit count at both resolutions.
Adding crop jitter to the pyramid at 128 px recovered some overall AP
but reduced small hits from 11 to 7. We retained both for the longer
training experiment. This was an exploratory choice with one seed.

## Resolution transfer

Two pilot runs first trained the pyramid with crop augmentation for six
epochs at 128 px and batch 16. We then changed image and batch sizes,
kept the same Adam instance and trained three more epochs. We validated
after each of these epochs.

| Phase | Batch | First mAP50 after switch | Best mAP50 | Final mAP50 | Small hits at best | FP/image at 15% recall |
|---|---:|---:|---:|---:|---:|---:|
| Initial 128 px | 16 | — | 8.73% | 8.73% | 7 | 4.50 |
| Continue at 256 px | 32 | 5.10% | 5.10% | 4.98% | 6 | 6.25 |
| Continue at 160 px | 64 | 9.61% | 10.50% | 10.50% | 9 | 2.42 |

We chose 160 px for the second phase. The inputs and the number of
updates changed together, so the pilot compares training recipes.
The throughput numbers above count all images after the first epoch,
including input staging, upload, training and host readback. The first
three resolution tests used NumPy NMS. Later runs used the optional CPU
helper. NMS runs outside the training timer. GPU memory is whole-device
usage sampled about every 250 ms. CPU activity and device clocks varied
between runs, so small throughput differences are inconclusive.

## Reproduce with Spark

Use the [quality guide](QUALITY_GUIDE.md) to prepare the original 128 and
160 px cache and larger pilot inputs. The 135-epoch run only needs the
original cache. Use an Ember build with the Adam rate setter. Point the
[local Spark dashboard](http://127.0.0.1:8765/) at the same run root.
Use a fresh prefix on repeat runs. Each run streams metrics and device
telemetry to its own directory, including the pilots.

From `experiments/yolo` in Bash with the environment activated:

```bash
set -e
export SPARK_ROOT="$HOME/dev/spark" OPENBLAS_NUM_THREADS=1
v="$HOME/dev/data/openimages/runs"
prefix="$v/yolo-hires"
opts=(--stage iou --deeper --augment --multiscale --assignment)
pilot() {
    local name=$1 epochs=$2
    shift 2
    bash quality_run.sh "$prefix-$name" "${opts[@]}" --count 8192 \
      --epochs "$epochs" --interval 2 "$@"
    python hires_report.py --spark "$prefix-$name"
}
for size in 128 256 320; do
    pilot "$size-b16" 6 --size "$size" --batch 16
done
# The optional NMS helper was enabled here in the measured runs.
libdir=$(mktemp -d)
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared nms.cpp -o "$libdir/oi20-nms.so"
export OI_NMS_LIB="$libdir/oi20-nms.so"
for size in 448 256; do
    pilot "$size-b8" 6 --size "$size" --batch 8
done
for size in 128 256; do
    pilot "pyramid-$size-b16" 6 --size "$size" --batch 16 --pyramid
done
pilot geometry-128-b16 6 --size 128 --batch 16 --pyramid --geometry
pilot geometry-plain-128-b16 6 --size 128 --batch 16 --geometry
opts+=(--pyramid --geometry)
pilot transfer-256-b32 9 --size 256 --batch 32 --low-epochs 6 --low-batch 16
pilot geometry-256-b32 6 --size 256 --batch 32
pilot geometry-128-b64 6 --size 128 --batch 64
pilot transfer-160-b64 9 --size 160 --batch 64 --low-epochs 6 --low-batch 16
```

### Full training

Use the same `opts` array including the pyramid and crop options.

```bash
live="$prefix-135-live"
bash quality_run.sh "$live" "${opts[@]}" --count 50000 --epochs 135 --interval 5 \
    --low-epochs 100 --low-batch 64 --size 160 --batch 64 --schedule
python hires_report.py --spark "$live"
```

Open [training](http://127.0.0.1:8765/?run=yolo-hires-135-live) or
[GPU telemetry](http://127.0.0.1:8765/?run=yolo-hires-135-live&tab=gpu)
on the machine running Spark. The live curves at a 0.1 score cutoff and
the validation-selected operating point serve different purposes.
The [verification script](hires_report.py) checks epochs, training order,
batch counts, phase changes, rate drops, checkpoints and saved validation
logits. Use `--spark` to add phase diagnostics to the dashboard.
Checkpoint files store parameters and normalization buffers. The latest
snapshot is replaced atomically at every validation after initialization.
Exact resumption would also require Adam moments and the optimizer step.

The 128 px and 160 px checkpoints are `low_best.npz` and `best.npz`.
After freezing the report's validation winner and cutoff, run the held-out
command once. These commands reproduce the 160 px selection.

```bash
bash quality_run.sh "$prefix-135-test" --test-checkpoint "$live/best.npz"
python quality_diagnostics.py "$live" --held-out "$prefix-135-test"
python predict_quality.py "$live/best.npz" image.jpg --score 0.94
```

The [test dashboard](http://127.0.0.1:8765/?run=yolo-hires-135-test)
shows the separate evaluation run. To inspect the 128 px validation
result use `python quality_diagnostics.py "$live" --low`.
