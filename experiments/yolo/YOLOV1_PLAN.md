# Reproducing YOLOv1 on PASCAL VOC

**Deferred experiment.** Reserve `experiments/yolov1/` for this work.
Keep the [Open Images experiments](README.md) independently reproducible.
Their classes, annotations, detector and AP calculation differ from VOC,
so their scores cannot measure progress toward the paper's result.

## Benchmark to reproduce

Use the **YOLO** row of Table 1 in [Redmon et al., CVPR 2016](https://arxiv.org/pdf/1506.02640).
The paper reports **63.4% mAP on VOC 2007 test** and **45 FPS** on a
Titan X with one image per inference. Fast YOLO and the combined detector
have separate results. Treat the speed figure as historical context for
measurements on different hardware.

| Item | Protocol |
|---|---|
| Detector training | [VOC 2007](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) and [VOC 2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/) detection `trainval` lists, 5,011 + 11,540 images |
| Held-out data | VOC 2007 `test`, 4,952 images, all 20 classes. Exclude these images from all training and tuning. |
| Scoring | VOC 2007 11-point interpolated AP at the 0.5 IoU boundary, averaged over the 20 classes. Report per-class AP and the mean. |
| Architecture | Figure 3, 448×448 RGB, 24 convolutions and two fully connected layers. Each of 7×7 cells predicts 20 shared class scores and two five-value boxes, giving 7×7×30 outputs. |

## Before starting

- Confirm dataset access, usage terms, storage and a compute budget for
  the next phase. Record official split IDs, archive hashes and class
  order. Keep datasets and weights outside Git.
- Recheck Ember's current CPU and GPU support for the required strides,
  padding, pooling, dense layers, LeakyReLU with slope 0.1, dropout,
  momentum SGD, weight decay and gradient accumulation. The current
  [SGD implementation](../../ember/optim/sgd.mojo) implements the plain
  update. Verify parameter groups and optimizer-state resume before a
  training run. Add focused parity tests for any missing behavior.
- Give every run a fresh Spark directory. Record source revisions, package
  versions, device, precision, seed, data and checkpoint hashes, timings,
  GPU samples and metrics. Keep trial data separate from the final test.

## 1. Verify inference and scoring

Build independent FP32 Ember and PyTorch implementations. Establish the
provenance, architecture, preprocessing and hash of any original detector
weights before conversion. The [Darknet file named yolov1.cfg](https://github.com/pjreddie/darknet/blob/master/cfg/yolov1.cfg)
uses batch normalization and a locally connected layer. Its filename
alone cannot establish a match to Figure 3. If authentic weights cannot
be verified, use shared synthetic parameters for implementation checks
and leave the pretrained accuracy result unresolved.

Compare activations layer by layer on fixed inputs, including flattening
order, final linear outputs, box decoding, per-class score products and
class-wise NMS. Implement VOC scoring separately from the OI-20 evaluator.
Check against the [VOC 2007 development kit](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/htmldoc/index.html)
on validation fixtures covering one-based inclusive coordinates, exact
threshold overlap, difficult objects, duplicates, ties and empty results.
Proceed once predictions agree within declared tolerances and both scorers
agree per class.

## 2. Train the detector with a verified pretrained backbone

Initialize the first 20 convolutions from a compatible ImageNet classifier.
Initialize the remaining four convolutions and two dense layers afresh.
Match Section 2.2 of the paper.

- Use the center cell and assign responsibility to the predictor with
  highest current IoU. Test the IoU confidence target, coordinate and
  square-root size errors, object and background confidence terms and
  shared class loss. Use coordinate weight 5 and background weight 0.5.
- Use SGD with momentum 0.9, decay 0.0005 and effective batch 64. Ramp
  from 0.001 to 0.01, then follow the reported 75/30/30 epoch stages at
  0.01/0.001/0.0001. The paper says approximately 135 epochs and leaves
  the warmup length ambiguous. Freeze the exact update schedule in advance.
- Apply 50% dropout after the first dense layer. Reproduce scale and
  translation jitter up to 20% and HSV exposure and saturation changes
  up to a factor of 1.5. Verify the transformed boxes visually.

Overfit a tiny subset and compare individual loss terms, gradients,
optimizer updates and resumed steps against PyTorch. Measure peak memory
on the 16 GB GPU. If necessary, accumulate microbatches to 64 and apply
momentum and decay once per update. Validate on a development split,
freeze all settings, then retrain on both full `trainval` lists. Score the
frozen model once on VOC 2007 test. Label any substitute initialization
or training changes explicitly.

## 3. Reproduce ImageNet pretraining

Budget this separately. Train the first 20 convolutions at 224×224
with average pooling and a classifier on the 1,000-class ImageNet task.
Compare single-crop top-5 accuracy on ImageNet 2012 validation with the
paper's 88% reference. Transfer the resulting weights and repeat phase 2
with the frozen protocol. Report this separately from imported weights.

## 4. Compare performance and optimize

After FP32 parity, compare Ember with PyTorch eager and compiled runs
on the same GPU. Match initialization, data order, updates, precision
and batch sizes. Measure BF16 separately and recheck accuracy. Repeat
with recorded seeds. Report cold start and compilation, warm training
images/s, peak memory, synchronized batch-one latency and FPS, and
end-to-end inference including preprocessing and NMS. State timer
boundaries explicitly. Use separate short Spark traces to explain
differences and verify each optimization against the fixed baseline.
