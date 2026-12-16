# OI-20 object detection

The [quality guide](QUALITY_GUIDE.md) covers the larger training set,
batch normalization, revised losses, optional second head and local
prediction. See [quality results](QUALITY.md) for the validation trials
and selected checkpoint. The [depth comparison](DEPTH.md) measures
deeper networks, cross-scale target assignment and learning rate schedules
with small-object recall and false positives at matched operating points.
The [resolution study](HIRES.md) covers the feature pyramid, crop
augmentation, 135-epoch training and live Spark monitoring.
The [loader comparison](LOADER.md) measures CPU batch preparation
and end-to-end training with Ember and PyTorch.

The [YOLOv1 reproduction plan](YOLOV1_PLAN.md) describes a separate
future experiment on PASCAL VOC 2007 and 2012.

## Original single-scale experiment

This YOLOv1-style experiment trains a small grid detector on 20 Open Images
classes. It compares Ember graph replay, PyTorch eager and compiled
channels-last PyTorch. The [measured runs](RESULTS.md) show that the
network learns, but its detection accuracy remains low.

The [model](ember_model.py) processes 128×128 RGB images through four
3×3 convolution, ReLU and max-pooling stages with 16, 32, 64 and 96 channels.
Another 96-channel convolution and ReLU feed a 1×1 projection. Each cell of
the 8×8 grid predicts objectness, two center offsets, square roots of relative
width and height, and 20 class scores. A weighted squared error on sigmoid
outputs masks background box and class terms. At most one target fits in
each cell. See [data, labels and metrics](DATA.md) for limitations.

## Run locally

Use an NVIDIA GPU and a Python environment with this checkout's Ember
wheel, NumPy and Pillow. For the matched comparison install CUDA PyTorch
2.15 and provide a local [Spark](https://github.com/nico-byte/spark)
checkout. Keep the GPU free of competing jobs. From `experiments/yolo`,
prepare the local OI-20 image and annotation cache following [DATA.md](DATA.md).

```bash
python data.py
scratch=$(mktemp -d)
python train.py --export-init "$scratch/initial.npz"
python train.py --init "$scratch/initial.npz" --mode ember --epochs 2 \
  --run-dir "$scratch/smoke"
python evaluate.py "$scratch/smoke/val_logits.npy"
```

For the full comparison the runner uses fresh processes, new Inductor and
Triton caches, and one shared initialization. Each mode trains for 25 epochs,
validates at initialization, epoch one, every fifth epoch and the final
epoch, then evaluates the held-out split once.

```bash
SPARK_ROOT="$HOME/dev/spark" bash run.sh "$scratch/matched"
python compare.py "$scratch/matched"
SPARK_ROOT="$HOME/dev/spark" OPTIMIZER=Adam bash run.sh "$scratch/adam"
```

The default optimizer is SGD at 0.03. Adam defaults to 0.001. Both
commands are independent full experiments. Each mode writes
`metrics.jsonl`, `gpu.jsonl`, `final.npz`,
`val_logits.npy` and held-out `logits.npy`. Keep telemetry private because it
includes the device UUID. For predictions from a final checkpoint see
[PREDICT.md](PREDICT.md). Checkpoints contain model weights and run metadata.
