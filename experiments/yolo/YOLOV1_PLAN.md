# Reproducing YOLOv1 on PASCAL VOC

**Not started.** This experiment runs alongside the release milestones. Its code
goes in a new folder, `experiments/yolov1/`, because `experiments/yolo/` holds
the Open Images detector.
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
  order. Keep datasets and weights outside Git. Check that any pretrained
  weights fit the [publishing terms](#5-publish-the-detector-on-the-hugging-face-hub)
  before using them.
- Recheck Ember's current CPU and GPU support for the required strides,
  padding, pooling, dense layers, LeakyReLU with slope 0.1, dropout,
  momentum SGD, weight decay and gradient accumulation. [SGD](../../ember/optim/sgd.mojo)
  has had momentum and weight decay, also per parameter group, since 0.5.3.
  The 0.5.7 tests resume SGD with momentum exactly across a learning-rate
  change. Check resume with weight decay as well before a training run.
  Dropout and average pooling are planned for 0.7. Add focused parity tests
  for any missing behavior.
- Give every run a fresh Spark directory. Record source revisions, package
  versions, device, precision, seed, data and checkpoint hashes, timings,
  GPU samples and metrics. Keep trial data separate from the final test.

## 1. Verify inference and scoring

Build independent FP32 Ember and PyTorch implementations. Establish the
architecture, preprocessing and hash of any original detector weights
before conversion.

**Start with the archived `yolo.weights` from 9 November 2015.** It is the only
file we found that matches Figure 3 and leaves out VOC 2007 test. Redmon
published the weights as plain downloads on his site, without a separate
licence. He later [wrote](http://web.archive.org/web/20160407204106/http://pjreddie.com/darknet/yolo/)
that he had accidentally deleted the original weights behind the paper's numbers,
so no file can be expected to give exactly 63.4%.

| File | Bytes | Network, judged by its size | Use here |
|---|---|---|---|
| [`yolo.weights`, archived](http://web.archive.org/web/20160311231454/http://pjreddie.com/media/files/yolo.weights) | 1,086,814,216 | Figure 3 with 7×7×30 outputs, as in the [config of the same day](https://github.com/pjreddie/darknet/blob/6103ecc4012ae8a93b96e808bc05f26cdef470d9/cfg/yolo.cfg) | Trained on the 2007 and 2012 `trainval` lists. First choice for the pretrained result. |
| [`yolo-all.weights`](https://data.pjreddie.com/files/yolov1/yolo-all.weights) | 1,086,814,216 | The same | Trained on all 2007 and 2012 data. Never score it on VOC 2007 test. Use it to check layer outputs only. |
| [`yolo.rescore.weights`](https://data.pjreddie.com/files/yolov1/yolo.rescore.weights) | 1,050,680,372 | The June 2015 version with 7×7×25 outputs, so one box per cell | Redmon recommended it for approximating his results, but it is not the final paper's network. |
| [`yolov1.weights`](https://data.pjreddie.com/files/yolov1/yolov1.weights) | 789,312,988 | Batch normalization, a locally connected layer and three boxes per cell, as in [yolov1.cfg](https://github.com/pjreddie/darknet/blob/master/cfg/yolov1.cfg) | Not Figure 3. |
| [LibreYOLO1b](https://huggingface.co/LibreYOLO/LibreYOLO1b) on Hugging Face, converted from a 2016 `yolov1.weights` | 777,018,888 before conversion | The same kind of network with two boxes per cell | Not Figure 3. Its card quotes the paper's 63.4%, not a score for these weights. |

The sizes include Darknet's 16-byte header. We compared sizes and configs on
24 December 2026 but did not download or run the files. Record the hash and
confirm that every byte loads into the expected layer. If that fails, use
shared synthetic parameters for implementation checks and leave the
pretrained accuracy result unresolved.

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

## 5. Publish the detector on the Hugging Face Hub

This step needs the Hub support planned for Ember 1.0 and a frozen detector
with its VOC 2007 test score. The maintainer approves the public upload.

**Decided on 24 December 2026:** publish the weights for non-commercial research
and education only.

### The dataset terms do not settle a licence for the weights

We read these terms on 24 December 2026. This is not legal advice.

| Source | What it says | What it leaves open |
|---|---|---|
| [ImageNet terms of access](https://www.image-net.org/download.php) | Use the database "only for non-commercial research and educational purposes". The researcher accepts full responsibility for its use. A for-profit employer is bound too. | Trained weights are not mentioned. The [Kaggle rules](https://www.kaggle.com/c/imagenet-object-localization-challenge/rules) for the 1,000-class subset repeat these terms and don't cover publishing weights either. |
| [VOC 2007](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/index.html) and [VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/index.html), "Database Rights" | Use of the Flickr images must respect Flickr's terms. Under the [current terms](https://www.flickr.com/help/terms), members keep the copyright in their photos. | Neither section mentions trained weights or grants a licence for the images. |
| [Darknet licence](https://github.com/pjreddie/darknet/blob/master/LICENSE) | "Darknet is public domain." | It does not name the weight files, or the ImageNet and VOC data behind them. |

Other projects handle ImageNet weights differently. The
[timm](https://github.com/huggingface/pytorch-image-models#pretrained-weights)
author advises assuming that the dataset licence applies to them.
[TorchVision](https://github.com/pytorch/vision#pre-trained-model-license)
says that its weights may carry terms from the training data and leaves the
decision to the user.

The non-commercial limit follows the ImageNet terms. Name every data and weight
source. Training the backbone ourselves in phase 3
does not avoid the ImageNet question. Do not upload any VOC or ImageNet image,
including example pictures in the model card. If the weights cannot be
published, publish the code, the recipe and the score without them.

### Write the model card

- State the architecture, input size, preprocessing, the 20 classes, the
  precision and the Ember version. Set `library_name` to Ember's Hub name.
- Give the measured VOC 2007 test mAP and per-class AP with the 11-point
  protocol, next to the paper's 63.4%. List every difference from the paper.
- Name the training data, the origin and hash of the backbone weights, the
  source revision, the seed and the Spark run.
- Set a licence that allows only non-commercial research and education. For custom
  terms, use `license: other` with a name and a link to the text. Describe the
  intended use and known failures.

### Check the download before making it public

Upload to a private repository first. In a fresh environment, install Ember
from PyPI and load the model by its Hub name at a fixed revision.

1. Compare the file hashes with the uploaded files.
2. Run fixed images from the development split through the original and the
   downloaded model. On the same device and versions, the raw 7×7×30 outputs and
   the final boxes, classes and scores must match bit for bit.
3. Repeat on the CPU and the GPU. Between the two, use the tolerances
   declared in phase 1.
4. Follow the loading example in the model card exactly as written.

Do not use VOC 2007 test for this check. Make the repository public once all
four pass and the maintainer has approved it.
