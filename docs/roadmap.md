# Roadmap

See the [road to version 1.0](#road-to-10), [development rules](#development-rules),
[YOLOv1 reproduction](#parallel-work-yolov1-reproduction), [OI-20 and Spark](#oi-20-and-spark),
[scope](#not-planned) and [known limits](#known-limits).

## Road to 1.0

Version 1.0 promises three things:

- Five reference models train on CPU and GPU within 5 % of PyTorch's time, with less
  memory. The targets are the MLP, CNN, ResNet-style network, LSTM and small transformer.
  Check the [measured results](performance/results.md) for each device and version.
- Invalid shapes, devices and types produce recoverable errors before a write or launch.
- Mojo and Python have stable public APIs with semantic versioning.

| Version | Milestone |
| ------- | --------- |
| 0.4.0 | Safety and error handling |
| 0.4.1 | Direct mixed-precision gradient writes and GPU benchmark diagnostics |
| 0.4.2 | Storage, strides and views |
| 0.4.3 | Autograd reliability |
| 0.4.4 | Reductions and broadcasting |
| 0.4.5 | Mathematical primitives |
| 0.4.6 | Numerical correctness |
| 0.5.0 | Stable training core |
| 0.5.1 | Multi-output formulas and fused parameter updates |
| 0.5.2 | Parameter groups, dynamic learning rates and gradient clipping |
| 0.5.3 | Optimizers |
| 0.5.4 | Learning-rate schedulers |
| 0.5.5 | Losses |
| 0.5.6 | Activations |
| 0.5.7 | Training integration, checkpoint verification and ONNX models |
| 0.6.0 | API review, documentation, full benchmarks and release |
| 0.7 | Convolutional layers and ResNet |
| 0.8 | Recurrent layers and LSTM |
| 0.9 | Transformer language model |
| 0.10 | Hardware coverage and performance |
| 0.11 | Diagnostics (suggestion) |
| 1.0 | Public API freeze |

**Suggestion** marks an idea that is not planned or approved work. Each one needs
a decision before anyone starts on it.

### Development rules

- Keep the official Mojo 1.3.0 and MAX 26.8.0 toolchain supported. The custom
  SDK is optional. Ember 0.5.3 was the last release for Mojo 1.2.0.
- Align the Python and Mojo APIs with each other and with PyTorch's naming
  and behavior. Document differences and test numerical agreement.
- Preserve existing checkpoints. Test loading earlier saves and resuming
  training whenever state or serialization changes.
- During development and for patch releases, run targeted regression tests
  for affected CPU and GPU paths. Protect RTX 5060 Ti performance with paired
  measurements against the previous implementation when a hot path changes.
- Run the [full benchmark suite](performance/gpu-playbook.md) for minor
  releases. Tie published measurements to the tested release, device,
  toolchain and PyTorch version.
- Stream every training run to Spark, including pilots and comparison runs.
  Use a unique run ID and record configuration, training and validation
  metrics, throughput and GPU telemetry when applicable.

### Parallel work — YOLOv1 reproduction

Follow the [YOLOv1 reproduction plan](https://github.com/embergrad/ember/blob/master/experiments/yolo/YOLOV1_PLAN.md)
alongside the training milestones. Keep the PASCAL VOC protocol and results
separate from the Open Images detector. Use the experiment to exercise
momentum SGD, weight decay, scheduling and LeakyReLU as they become available.
Feed gaps in convolution, pooling and dropout support into 0.7. Reproducing
the paper's results is independent of the 0.6.0 release.

The trained detector is planned as the first Ember model on the
[Hugging Face Hub](#10-the-api-is-frozen) in 1.0. Publish it with its measured
VOC 2007 test score and any differences from the paper. Before that, check that
the terms of the training data and any imported weights allow it.

### OI-20 and Spark

This experiment runs alongside the release milestones. It has no bearing on
release readiness. Use only the OI-20 subset of Open Images. Inspect annotations
first and fetch only the source images selected for the subset. Never download
the full image collection.

OI-20 contains single-object crops from 20 classes, with 50,000 training,
5,000 validation and 5,000 test examples at 128 × 128 RGB. OI-Small uses
5,000 training and 500 validation examples from the corresponding OI-20
splits. Use the same crops at 64 × 64 for quick checks and at 128 × 128
for the runtime estimate. Keep the test split out of calibration.

| Phase | Work and verification |
| ----- | --------------------- |
| 1 | Inspect the annotations and generate a deterministic manifest of classes, splits, image IDs and crop boxes. Keep each source image in one split. |
| 2 | Pack the crops into binary shards. Check that the batch loader reproduces the manifest's labels and split counts. |
| 3 | Implement an RGB CNN and its Ember training loop with mixed BF16 precision, batches of 128, SGD and cross-entropy. |
| 4 | Save and restore training state. Compare resumed steps with uninterrupted training on the same batches. |
| 5 | Extend the optional Spark tracing in Ember to convolution and pooling. Check that GPU work is attributed to the right steps and operations. |
| 6 | Use the Spark 0.1 local dashboard to inspect training metrics, throughput and GPU telemetry. |
| 7 | Check correctness on OI-Small at 64 × 64. Measure throughput again on the same samples at 128 × 128 and present an OI-20 runtime estimate for review. |
| 8 | Only after reviewing the estimate, run 25 sustained epochs on OI-20. Record training time, validation metrics and final test results. |
| 9 | Compare with PyTorch eager and compiled runs using the same model, splits, inputs, precision, optimizer, partial-batch learning rate and timing boundaries. |

**Phases 1–9 complete on the RTX 5060 Ti.** The full 25-epoch runs include
held-out evaluation and [matched PyTorch comparisons](https://github.com/embergrad/ember/blob/master/experiments/openimages/TORCH_PIPELINE.md).
The [core transfer checks](https://github.com/embergrad/ember/blob/master/experiments/openimages/CORE_TRANSFERS.md)
cover synchronous and double-buffered training, Spark traces and checkpoint
resume across upload modes.

### Generalizing GPU kernels beyond OI-20

**Steps 1–5 complete on the RTX 5060 Ti.** The [device profiles](performance/gpu-tuning.md)
separate eligibility from the measured defaults. Suite 1.2 covers larger
shape families and [runtime tuning](performance/runtime-autotune.md) is
optional. The [training checks](https://github.com/embergrad/ember/blob/master/experiments/openimages/FAMILY_CONTROLS.md)
cover the default settings. Other devices still need their own measurements.

1. Separate correctness requirements from performance choices for fused
   max-pool and ReLU backward, RGB convolution forward and weight gradients.
   Keep the general path for unsupported layouts, types and parameters.
2. Test shape families including arbitrary batch sizes, rectangular images,
   channel counts and boundaries. Compare gradients and outputs against the
   general kernels and reserve unseen shapes for verification.
3. Keep the existing device settings reproducible. Add opt-in family choices
   to profiles and benchmark both paths in alternating order. Enable broader
   defaults only where timings support them on the measured device.
4. Offer optional runtime tuning before graph capture. Cache validated
   choices by device, operation and shape. Keep ordinary execution and graph
   replay free of tuning work and preserve explicit overrides.
5. Test the installed wheel and repeat paired OI-20 controls, full training,
   held-out evaluation and checkpoint checks against the previous version.

### 0.4.0 — Safety and error handling

1. Maintain the [operation inventory](operations.csv), including device, dtype, gradient, Python and
   broadcasting support. Track validation separately from availability.
2. Run native Mojo and Python correctness tests on pull requests. Include invalid
   inputs, numerical gradients and comparisons with PyTorch 2.15 as coverage grows.
3. Check elementwise operations first, then indexing, slicing, copies, reductions,
   matrix products, layers, losses and optimizers. Validate shape, layout, device,
   dtype, bounds and in-place restrictions before writes. Define scalar and empty
   behavior. Reject unsupported cases explicitly until implemented.
4. Propagate recoverable errors through Mojo and Python. Test that a failed call
   leaves destinations unchanged and a subsequent valid call succeeds.

Keep checks at dispatch boundaries. Include GPU correctness tests for affected
paths and investigate reproducible slowdowns.

The inventory covers exported operations in `ember.ops` and `ember.autograd` and
public tensor operations, excluding metadata and unsafe pointer access. Device
columns describe Mojo support across those interfaces. The dtype column gives the
common test baseline. The suite column points to the relevant contract tests.
`pending` means the safety review is still open. Run `python test/check_operations.py`
when adding an operation.

#### Current 0.4.0 behavior

- Mojo callers should use `raises` or catch errors when constructing tensors,
  layers and optimizers, indexing a tensor or calling its arithmetic methods.
  Element access takes one non-negative index per axis on a CPU tensor.
  Flat `load` and `store` require contiguous CPU storage. `item()` requires
  exactly one CPU element.
- A 2D slice must fit its parent. Empty slices are valid, including a zero-length
  slice at the end of an axis. Empty sums return zero. Empty means and empty
  loss batches raise an error.
- `view(shape)` shares contiguous storage. `clone()` and `reshape(shape)`
  materialize independent, row-major data on the same device, including for
  rectangular slices. `copy_from` rejects partial overlap. A matrix product
  cannot write its result over either input.
- In Python, cross-entropy takes a vector of integer labels. Host labels are
  range checked. GPU-resident labels keep the asynchronous kernel contract
  described below.

### 0.4.1 — Mixed-precision gradients and GPU benchmarks

The [release](https://github.com/embergrad/ember/releases/tag/v0.4.1) converts
the first mixed-precision gradient directly into the parameter gradient buffer.
It also adds paired benchmark ratios and captured convolution weight-gradient timings.

### 0.4.2 — Storage, strides and views

The [0.4.2 release](https://github.com/embergrad/ember/releases/tag/v0.4.2)
established the storage rules used by the autograd work below.

1. Define storage offsets, ownership, aliasing and overlapping writes. Test
   nested views, empty tensors and rejected writes on CPU and GPU.
2. Document and test when `view`, `reshape` and `transpose` share storage or copy.
   Add `contiguous`, `permute`, `squeeze` and `unsqueeze` with explicit storage
   behavior. Cover the Mojo and Python interfaces.
3. Extend rectangular slice support to general strided copies and elementwise
   reads. Keep contiguous inputs on the existing fast paths.

### 0.4.3 — Autograd reliability

1. Accumulate branch and parameter gradients. Reject handles from another tape
   or an earlier step, including after a reset reuses the same index.
2. Check saved storage for writes through Ember aliases before backward starts.
   Borrowed NumPy memory and raw pointers must stay unchanged.
3. Differentiate views, rectangular slices, copies and axis reordering on CPU
   and GPU. Support `detach`, frozen parameters and `no_grad`.
4. Compare gradients with PyTorch and expose float32 CPU `gradcheck` in
   Mojo and Python. See the [autograd contracts](autograd/design.md#gradient-controls).

### 0.4.4 — Reductions and broadcasting

1. Share axis normalization and shape rules for reductions and broadcasting.
2. Run [axis reductions](guide/tensors.md#reductions) on CPU and GPU with
   negative axes and `keepdim`. Keep the whole-tensor and row sum kernels.
3. Add zero-stride `expand` and `broadcast_to` views. Reject overlapping writes.
4. Broadcast binary arithmetic across singleton and missing leading axes.
5. Sum gradients back to the original operand shapes. Define tied extrema
   and zero standard deviation. Keep `argmax` outside the gradient graph.
6. Compare outputs and gradients with PyTorch and numerical checks, including
   empty shapes and non-contiguous views.

### 0.4.5 — Mathematical primitives

- Complete tape arithmetic with subtraction, division, negation, powers and scalars.
  Add `exp`, `log`, `sqrt`, `abs`, `clamp`, comparisons, boolean masks and `where`.
- Add `ones`, `full`, `arange`, `rand`, `randn`, `zeros_like`, int64 labels and casts.
- Support differentiable indexing, slicing, `cat`, `stack`, `split` and batched
  matrix multiplication with gradients for both operands.
- Extend lookups and masks with `masked_fill`, `tril`, `triu`, `gather`, `index_select`,
  `one_hot`, `topk` and `sort`.

### 0.4.6 — Numerical correctness

1. Correct `exp` at infinities, NaNs, overflow and underflow, `log` near one,
   and comparisons with NaNs on CPU and GPU.
2. Check GPU cross-entropy against a higher-precision reference for confident
   predictions and large logits. Check both the loss and its gradient.
3. Add targeted boundary and special-value regressions for both APIs.
4. Share validated math implementations across operations while preserving
   the official Mojo 1.2.0 build. Keep performance claims for measured releases.

In parallel, track [Mojo limitations](mojo-limitations.md). Reproduce issues on
stable and upstream before preparing patches. An experimental toolchain is
optional. The stable training core must work on the official distribution.

### 0.5.0 — Stable training core

The [0.5.0 release checklist](release-readiness.md) describes how to
verify an installation and publish measurements.

- [x] Add named Python parameters, persistent and transient buffers, recursive
  `train()` and `eval()`, and device movement with float32 master weights.
- [x] Expose SGD and Adam snapshots and exact host Philox stream restoration.
- [x] Save [Python training checkpoints](guide/save-load.md#resume-python-training)
  and compare resumed updates against uninterrupted CPU and GPU runs.
- [x] Check the operation and gradient inventory, generated Mojo and Python
  references, binding coverage and strict site build.
- [x] Run installed-wheel tests with a visible GPU and recheck checkpoint,
  module and optimizer behavior with CUDA masked.
- [x] Verify the release script preview and generated package metadata in
  an isolated checkout. List the versioned benchmark suite.
- [x] Complete native CPU and GPU regression checks, including the updated
  strided transfer test.
- [x] Verify the published artifacts and run the
  [minor-release suite on the tagged build](performance/results/2026-12-18-nvidia-geforce-rtx-5060-ti-ember-0.5.0-pytorch-2.15.0-cu132/index.md).

### 0.5.1 — Formula engine

Use [tuple formulas](getting-started/python.md#update-a-parameter-and-its-state-together)
to update parameters and optimizer state in one pass.

- [x] Expose two to four results through Python's `ember.compile`, matching
  [Mojo `map` and `map_`](guide/tensors.md#a-formula-with-several-results).
- [x] Keep float32 parameters, gradients and optimizer state on the same device.
  Check buffer lifetimes, alias rejection and replay with fresh gradients.
- [x] Compare both APIs on identical inputs and measure user-defined updates
  against built-in optimizers after first-call compilation.
- [x] Support generic maps with the optional Mojo 1.2.0+ember.5 SDK and
  keep generated maps on the standard Mojo 1.2.0 installation.
- [x] Label compiled formulas in Spark and isolate instrumented builds
  from the normal formula cache.
- [x] Improve long float32 matrix products on CPU by combining groups
  of partial sums in float64.

### 0.5.2 — Optimizer infrastructure

- [x] Support ordered parameter groups and independent learning rates for
  SGD and Adam in [Mojo](guide/training.md#parameter-groups-and-gradient-clipping)
  and [Python](getting-started/python.md#parameter-groups-and-gradient-clipping).
- [x] Read rates from device memory so changes apply on the next CUDA graph
  replay without recapture. Keep optimizer state across rate changes.
- [x] Clip gradients by global L2 norm or element value before the update.
  Compare CPU updates and CUDA graph replays with PyTorch.
- [x] Preserve single-group checkpoints and validate group sizes and rates
  when restoring a grouped optimizer.

### 0.5.3 — Optimizers

- [x] Add momentum, dampening, Nesterov momentum and weight decay to `SGD`.
- [x] Add per-group weight decay and decoupled weight decay to `Adam`, with
  the rounding of `torch.optim.Adam` on the CPU on every device, and
  implement `AdamW`.
- [x] Implement `RMSprop` and `Adagrad` with per-group settings that apply
  on graph replay.
- [x] Compare parameters and optimizer state with PyTorch across
  successive updates on the CPU, the GPU and CUDA graph replay. Save every
  optimizer in [state format version 3](guide/save-load.md#optimizer-state-format)
  and load 0.5.2 states. See [Moving to 0.5.3](project/moving-to-0.5.3.md).

### 0.5.4 — Learning-rate schedulers

- [x] Add [ten schedulers](guide/training.md#choose-a-schedule) in Mojo and
  Python, covering step, cosine, linear warm-up, one cycle, reduce on
  plateau and user-defined functions.
- [x] Calculate rates on the host in Float64 from the current group rates.
  Validate every group before writing the optimizer tables, and advance the
  schedule only after the writes succeed.
- [x] Compare the rates of two groups with unequal starting rates against
  PyTorch in eager execution and CUDA graph replay, including manual edits,
  the warm-up to cosine switch and the cosine minimum.
- [x] Save [scheduler state](guide/save-load.md#resume-a-schedule) separately
  from the checkpoint and compare resumed updates with uninterrupted runs.
  See [Moving to 0.5.4](project/moving-to-0.5.4.md).

### 0.5.5 — Losses

- [x] Extend cross-entropy with [label smoothing, ignored labels, class
  weights and an unreduced output](guide/losses.md) in Mojo and Python. Keep
  the results and the GPU work of existing calls.
- [x] Add `nll_loss` with the `NLLLoss` callable, binary cross-entropy with
  logits, L1, Huber and KL divergence, each with `none`, `sum` and `mean`.
  A public `log_softmax` stays in 0.9.
- [x] Compare losses and gradients with PyTorch in eager execution and CUDA
  graph replay. Combine smoothing and ignored labels with unequal upstream
  gradients, and check every ignored row and the all-ignored mean.
- [x] Test binary cross-entropy directly on extreme positive and negative
  logits without clamping sigmoid probabilities.
  See [Moving to 0.5.5](project/moving-to-0.5.5.md).

### 0.5.6 — Activations

- [x] Implement GELU, SiLU, LeakyReLU, ELU and Softplus as `map` formulas. Test
  outputs and gradients near branch boundaries and at extreme inputs.
- [x] Compare the tanh approximation of GELU with PyTorch on transposed and
  sliced inputs. Check gradients on the original tensor, including zeros
  outside the slice.
- [x] Add a directional gradient check for the new activations. Perturb the whole
  input in a fixed direction and compare the change in a weighted sum of the
  outputs with the gradient along that direction. Swap two output weights to
  prove that the check catches a wrong gradient. One direction can miss
  errors, so keep the exact checks for zeros outside the slice and the tests
  near branch boundaries.
- [x] Give Softplus and ELU stable formulas with their own derivatives. Compute
  Softplus as `(max(z, 0) + log1p(exp(-abs(z)))) / beta` with `z = beta * x` and
  a sigmoid derivative. With the default options, small values survive at -20 and
  the slope at zero is 0.5. Use `expm1` for ELU and keep its input at zero or
  below, so that the unused branch cannot overflow.
- [x] Accept [sliced and transposed tensors](guide/activations.md#apply-it-to-slices-and-transposed-inputs)
  in all five activations on the tape. Pack the input only when needed, and send
  the gradient back through the view to the original tensor. Custom `map`
  formulas on the tape still require contiguous inputs.

### 0.5.7 — Training integration

- [x] Save and restore scheduler state alongside model and optimizer state.
  Reload from disk on either side of a learning-rate change and recapture
  GPU graphs. Compare the next update, group rates, optimizer buffers and
  random number stream with uninterrupted training.
- [x] Test two branches that share an intermediate value. Detach one branch and
  check that the other still contributes its full gradient to the shared
  parameter. With both branches connected, check that their gradients add.
- [x] Verify mixed-precision updates, numerical parity with PyTorch and end-to-end
  training on CPU and GPU, including CUDA graph replay.
- [x] Add an optional grouped-transfer mode. Prepare and upload several mini-batches
  together, replay the graph once per mini-batch without changing any optimizer
  update, then read the losses back together. Keep per-step loss reporting as
  the default because grouping delays feedback and requires extra buffers.
- [x] Count replays, optimizer updates, grouped loss reads and recaptures in the
  training-step tests. For example, five mini-batches in groups of two need
  five replays, five updates, three loss reads and no recapture after
  preparation. Compare every loss and the final optimizer state with per-step
  reporting, which stays the default. Confirm the actual transfers in a
  separate trace.
- [x] Measure MNIST and SD19 separately with the same grouping for Ember and PyTorch.
- [x] Test that the optimizer still updates correctly after a GPU
  capture fails partway. Start with nonzero Adam moments, record `step()`, then
  raise an error before the capture ends. Check that weights, moments and step
  counts did not change. Then capture again and compare the next update with a
  run that had no failure. This closes a test gap. It is not a known bug.
- [x] Export a model to ONNX from Python. An exporter writes each layer of a
  `Sequential` as ONNX nodes, with the parameters as initializers. It covers
  models with a fixed input shape, built from Ember's own layers. Compare the
  outputs with ONNX Runtime.
- [x] Import an ONNX model as a `Sequential` that Ember can run and train. Accept the
  same layers, including the forms that PyTorch exports, and reject every other
  graph with an error that names the unsupported part.

Use the same grouping for Ember and PyTorch in benchmarks. A separate script
ran both frameworks in one process to measure the effect of grouping within
each framework. The README compares the frameworks in separate processes.

In four pairs of 30-epoch MNIST runs per framework on an RTX 5060 Ti,
groups of 16 cut median training time from 6.84 s to 3.67 s for Ember and
from 6.98 s to 4.32 s for PyTorch. Losses and predictions matched bit for
bit within each framework.

On SD19, groups of 16 were slower than groups of 1 in both frameworks. We
measured this in one run with other work on the GPU, so the size of the
difference isn't settled. Repeated runs on an idle GPU are planned for 0.6.0.

### 0.6.0 — Review and release

Review the Python and Mojo APIs, update guides, examples and reference
documentation, and verify the installed packages. Run the full minor-release
benchmark suite and investigate regressions. Publish the release and its
versioned results after verification.

- [x] Reject integers that don't fit an integer tensor in Python, and add
  `ember.zeros`.
- [x] Give mean squared error `mean`, `sum` and `none`, and add a
  [class for every loss](guide/losses.md#set-the-options-once) in Mojo and Python.
- [x] Run one Mojo `Module` on float32 and bfloat16 tapes, in eager execution
  and CUDA graph replay.
- [x] Scale the learning rates of all parameter groups with `scale_lr`. In Python,
  refuse to read one rate from groups with different rates.
- [x] Save and restore the scheduler [in the checkpoint](guide/save-load.md#resume-a-schedule),
  and load only the weights [for evaluation](guide/save-load.md#evaluate-a-checkpoint).
  See [Moving to 0.6.0](project/moving-to-0.6.0.md) for these changes.
- [ ] Repeat the grouped MNIST and SD19 comparison on an idle GPU, with several
  alternating runs per setup. The RTX 5090 session ran each setup only once,
  for three epochs.
- [x] Compare the release candidate with 0.5.7.post1 in the full suite on an RTX 5090.
  No check confirmed a regression.
- [ ] Settle the [eight undecided checks](project/release-0.6.0.md#the-eight-undecided-checks)
  and the [undecided convolution shape](project/release-0.6.0.md#the-undecided-shape-of-the-rtx-5090-profile)
  of the RTX 5090 profile.
- [ ] Publish a versioned benchmark report measured with the released package.
- [x] Before the release, make `scripts/release.py` refuse a post-release whose base
  version was never released, such as `0.5.8.post1` without 0.5.8.
- [x] Make it also refuse a post-release that changes package code since its base
  version. The wheel comparison for 0.5.7.post1 was a separate check.

The API review approved a starting gradient for outputs with several elements in
Python. The implementation has no version yet. The approved behavior:

- `rows.backward(seed=weights)` and `tape.backward(rows, seed=weights)` start from
  `weights`. Calls on one-element outputs stay as they are.
- Larger outputs require the seed: a float32 tensor on the same device with exactly
  the shape of the output. It gets no gradient, and Ember never changes it.
- On a bfloat16 tape, Ember converts the seed to bfloat16.
- A captured step keeps the seed's buffer alive and reads its current contents on
  each replay.

### 0.7: layers for convolutional networks

YOLOv1 continues in parallel. Build the character GPT and KWT-1 examples first
in 0.9, then GPT-2 and Whisper Tiny in 0.10. No model example holds up a release.
Training runs and GPU rentals need separate approval.

- `BatchNorm1d`, `BatchNorm2d`, `GroupNorm` and `Dropout`, with `train()` and `eval()`.
  YOLOv1 drops 50 % of the first dense layer's output during training.
- Add `ModuleList`, `ModuleDict` and `Identity`.
  Use `ModuleList` for repeated blocks in all four transformers.
- `AvgPool2d`, `AdaptiveAvgPool2d`, `MaxPool1d`.
  YOLOv1 uses average pooling only in the 224 × 224 ImageNet classifier. Budget
  that training separately and check single-crop top-5 accuracy before transfer.
- `Conv2d` with dilation and groups, and a fast path for strided convolutions.
  Check YOLOv1's 7 × 7 and 3 × 3 stride-2 layers against the existing path.
  The detector needs neither groups nor dilation.
- `Conv1d`, `ConvTranspose2d`, `Upsample` (nearest and bilinear) and padding.
  Check the two padded `Conv1d` shapes Whisper Tiny needs: kernel size 3 and
  strides 1 and 2.
- **Suggestion:** keep the random state of `Dropout` on the device and advance it on every
  replay, so that a captured step does not repeat one mask. Capture alone and `eval()`
  leave the state unchanged.
  **Open decision for the maintainer:** saving this state needs a change to the
  checkpoint format. Without it, only fresh runs are reproducible, not resumed ones.
- **Suggestion, optional and after `BatchNorm2d`:** fold a trained `BatchNorm2d` into the
  weights and bias of the convolution before it, in a separate copy for inference. Never
  change the training weights.
- **Suggestion:** check that `BatchNorm` saves the right variance for evaluation. Training
  divides by N, but the saved running variance uses N - 1. For a channel with the values 1
  and 3, these are 1 and 2. Compute both from one reduction, and update the saved values
  once per training step. Test them after replay and resume. Capture alone and `eval()`
  leave them unchanged.

**YOLOv1 can train eagerly in 0.7.** YOLOv1 and the character GPT need fresh
dropout masks for training on replay and saved random state for exact replay
after resume. Both decisions remain open. KWT-1 uses zero dropout. GPT-2 import
and Whisper Tiny fine-tuning without dropout need neither decision.

Keep the [reproduction](#parallel-work-yolov1-reproduction) outside the layer API:

1. Build the 448 × 448 detector with the existing `MaxPool2d`, LeakyReLU (0.1) and
   linear layers. Check the source, licence, hash, layout and preprocessing of any
   imported weights. Convert them to named arrays for `load_state_dict`. Even the
   float32 backbone exceeds the 0.5.7 ONNX import limit. Compare layer outputs and
   7 × 7 × 30 predictions with an independent PyTorch model in float32. Use shared
   synthetic weights for this check if no matching detector is available.
2. Decode boxes, multiply class scores by confidence and suppress overlapping boxes
   per class. Check VOC 2007 11-point AP against the development kit, including ties,
   difficult objects, duplicates and the 0.5 overlap boundary. Keep the test set sealed.
3. Load the VOC 2007 and 2012 `trainval` lists, images and XML annotations. Apply the
   same scale and translation to images and boxes, jitter colour and build cell targets.
   Assign the centre cell's predictor with the highest current intersection over union
   (IoU). Check the squared errors and gradients for position, square-root size,
   confidence (IoU or background) and shared class scores. Weight coordinates by 5
   and background confidence by 0.5.
4. Transfer the first 20 convolutions from a verified classifier. Overfit a tiny split,
   then check a resumed update. Scale each microbatch loss by its share of the 64
   images and accumulate gradients before one momentum, decay and scheduler update.
   Grouped transfers alone still update once per microbatch. Freeze the recipe on
   development data before retraining and scoring VOC 2007 test once.

### 0.8: recurrent layers

- `nn.Embedding`: a lookup of rows by token id, whose gradient adds each output row into
  the row it came from. `gather_rows` is the forward pass on the CPU.
  For GPT, test repeated IDs on the GPU and new IDs on replay. Share the token table
  with the output projection. Check that both gradients reach one parameter and it
  gets one update, including after a reload. Whisper Tiny uses the same arrangement.
- **Suggestion:** give `nn.Embedding` an optional `padding_idx`. A lookup of that row adds no
  gradient, but the row stays readable, and another use of the same weight can still change
  it. Gradients of repeated tokens add up in a fixed order, so that every run gives the
  same result.
- `nn.RNN`, `nn.LSTM`, `nn.GRU` and their cells. The cell h = tanh(W x + U h + b) is
  `linear`, `add` and `tanh`. A parameter that is used at every time step already gets
  its gradients added up. The layer unrolls the cell over the time steps. The slice and
  the concatenation of 0.4.5 take one step out of the input and join the hidden states.
- The LSTM cell update returns c and h in one multi-output `map` kernel.
- **Suggestion:** keep the gradients of both c and h in that update. Formulas with several
  results do not work on a tape today. Try one forward kernel with two tape records: first
  c, then h as a function of c. Test losses that read only h, only c and both.
- On the GPU, a captured step removes the launch cost of the unrolled steps when the
  sequence length is fixed.

Prepare sequences in the examples, outside graph capture:

- For GPT, save the vocabulary and split the text before sampling fixed-length windows.
  Shift targets by one token and check that no window crosses the split. Save the
  sampling position and random state so a resumed run sees the same next batch.
  Use a reversible character table for Tiny Shakespeare.
- For both speech models, load labelled audio by split, resample to 16 kHz mono
  and check windowed spectra and mel filters on fixed clips, including silence.
  Neither model needs a public FFT API or a CTC loss.
- For Keyword Transformer (KWT-1), keep speakers in one split and
  sample silence and unknown words. Mix noise and shift one-second clips before
  computing 98 × 40 cepstral features per batch on the host. Apply time and frequency
  masks afterwards. Keep augmentation out of evaluation.

### 0.9: the transformer

- `softmax` and `log_softmax` along an axis, with an optional mask for causal attention,
  as one kernel for each pass.
  Test the causal mask used by GPT and the Whisper Tiny decoder with synthetic
  inputs. Changing a future token must not affect earlier logits.
- **Suggestion:** keep NaN and infinity in masked positions out of the outputs and gradients.
  Select these positions away before each sum, because NaN times zero is still NaN. A NaN
  in a position that is not masked must stay visible.
- `LayerNorm` as a kernel for each pass: the mean and the variance of each row.
  Support learned scale and optional bias. GPT normalizes before each sublayer.
  KWT-1 normalizes after the residual addition.
- `nn.MultiheadAttention`, `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer`.
  Check self-attention with and without a causal mask and cross-attention with unequal
  sequence lengths. Use the existing batched products and reshape batch and time into
  rows for `linear`. Test padding masks separately from ignored loss targets.
- **Suggestion, an optional experiment that does not hold up 0.9:** rebuild the attention
  probabilities in tiles during the backward pass instead of saving them. Save one number
  per row. Start with causal self-attention without dropout, and compare all three input
  gradients with the normal path. Stop if the peak memory does not fall or the model gets
  slower.

**The character GPT and KWT-1 can train eagerly in 0.9.** Keep data formats and
evaluation in the examples. Neither example waits for pretrained weights.

- Build GPT from causal self-attention blocks with learned positions, residuals and
  GELU, without an encoder or cross-attention. Use the existing AdamW, warm-up and
  clipping. Flatten token scores for cross-entropy, exclude padding and report held-out
  loss per valid token. Generate from a prompt with a rolling context, greedy decoding
  and seeded temperature sampling. Compare the next logits after a checkpoint reload.
  Start with the character GPT on Tiny Shakespeare and report loss per character.
- Build KWT-1 with a frame projection, learned positions, a class token
  and a bidirectional encoder. Use smoothed cross-entropy and report 12-label Speech
  Commands v2 accuracy.
- **Suggestion:** for a custom wake word, collect licensed positives and hard negatives,
  tune a sliding-window threshold and cooldown on validation audio, then measure misses,
  false alarms per hour and latency on unseen continuous audio.

**Open question:** until 0.10, should YOLOv1, GPT and speech use their own sample order
with [BatchPipeline](guide/pipeline.md) and external GPU memory readings, or should full
training wait for the shared iterator and memory counters? Small checks can run earlier.

### 0.10: hardware and what surrounds training

- The [measured profiles](performance/gpu-tuning.md) cover the RTX 5060 Ti and
  A100-SXM4-80GB. Measure end-to-end training throughput and test additional
  data center GPUs. Evaluate AMD and Apple silicon separately
  where the backend or instruction set needs different kernels.
  Keep development and short tests on the RTX 5060 Ti. Before a full YOLOv1, GPT
  or speech run, estimate time and cost from a representative pilot on one approved
  RTX 5090 or RTX PRO 6000. Get approval before renting even for the pilot.
- A batch iterator over arrays: shuffled, with or without the last partial batch, copied
  to the GPU.
  Check that image targets, token windows and speech features stay paired with their
  labels across shuffling, a partial batch and resume.
- The number of CPU threads as a setting, and the GPU memory in use as a number.
- Memory accounting that counts each shared GPU allocation once, across views and
  graphs, until its last owner releases it. Report memory owned by graphs separately
  from other live allocations. Neither number is the memory that the driver reserves.
  Do not change the allocator or wait for the GPU to count.
  Measure peak use for YOLOv1's dense weights, GPT's vocabulary scores and speech
  attention, including saved activations, gradients and optimizer state. Compare
  microbatch sizes at the same effective batch and check the update before timing.
- **Suggestion, after the memory accounting:** let the last backward formula that reads an
  output gradient reuse its buffer. Keep a separate buffer for shared or retained
  gradients. Accept the change only if the accounting shows less memory, with equal
  gradients and no slower step.
- A benchmark suite that fails when a kernel gets slower, and the matrix products that
  are still more than 5 % behind cuBLAS.

**GPT-2 and Whisper Tiny follow the two smaller examples in 0.10.** Neither
import holds up the other model, the smaller examples or the release. Keep weight
conversion in the examples. The 0.5.7 `Sequential` importer cannot load these graphs.

- Use byte-pair encoding with each checkpoint's vocabulary, merges and special
  tokens. Compare token IDs and decoded text on punctuation and non-ASCII input.
- Import GPT-2 (124M) first. Map the combined query, key and value weights and
  projection layouts, preserve tied weights and use tanh GELU. Compare logits and
  greedy completions on fixed prompts. Report WikiText-2 perplexity with the scoring
  protocol. Training from scratch on a different corpus is an optional later run.
- Import Whisper Tiny (39M). Pair transcripts with 30-second padded audio and
  prepare 80 log-mel bands offline. Use sinusoidal audio positions and a causal
  decoder with learned positions and cross-attention to the encoder. Check encoder
  outputs and decoder logits on fixed clips before fine-tuning on LibriSpeech with
  shifted transcript tokens and padding ignored. Decode greedily from the language
  and task prompt to the end token. Compare word error rates before and after
  fine-tuning with the same text normalization.

Nice to have, and no condition for 1.0:

- **ONNX export of any recorded model**, beyond the `Sequential` models of 0.5.7. One
  forward pass on the tape is the graph: an exporter writes each
  recorded operation as an ONNX node, with the parameters as initializers. A node of the
  tape already holds the name of its operation, its inputs and its attributes. Thus the
  exporter is a table from those names to ONNX operators. A formula of `ember.compile` is
  an expression tree and exports as elementwise nodes. A Mojo `map` formula is compiled
  code and cannot be exported.
- **Export of a recorded graph** with its weights in Ember's own format, to run a model
  without the code that built it.

### 0.11: diagnostics (suggestion)

This whole version is a suggestion. Each diagnostic is off by default and adds no work to a
normal step.

- **Formula compilation.** Explain why `ember.compile` traced or compiled a formula again.
  Separate a new trace, a file found in the cache and a new Mojo build. Name what changed,
  without printing argument values.
- **First NaN or infinity.** Name the first operation whose output or gradient is not finite.
  This check waits for the GPU, so it runs only on eager steps.
- **Missing gradients.** List the parameters that got no gradient in a step. Say whether each
  one is frozen, was not used or has no path to the loss.
- **Captured steps.** Show what a `StepGraph` recorded: its kernels and copies, and the
  shapes and scalars that stay fixed on replay.
- **Hidden copies.** Report each operation that packs a strided input into a temporary
  tensor, with the size of the copy.
- **Kernel choice.** Report which matrix product or convolution kernel a call uses, and why it
  did not qualify for a faster one. `autotune` reports its choice for three operations only.
- **Accidental waits.** Report the first call in a chosen part of an eager step that makes the
  CPU wait for the GPU, and why. Copies on the GPU and streams that wait for an event do not
  count. This check cannot see every wait in the driver or in other libraries.
- **Wrong gradients.** Find the operation whose gradient is finite but wrong, by comparing it
  with a numerical gradient on copied inputs. Start with `map` formulas that have a
  handwritten derivative. Skip points where the derivative jumps. Never change the gradients
  of the model.

### 1.0: the API is frozen

- A review of the names in Mojo and Python, and the last renames.
- No "planned" entry is left in the [Python bindings](python-bindings.md).
- The reference documentation is complete.
- A statement of which Mojo versions a release supports. Ember is compiled on the user's
  machine, so a Mojo release can break it.
- [ ] [Hugging Face Hub support](https://huggingface.co/docs/hub/en/models-adding-libraries).
  Upload a trained model from Python with a model card, and load it again by its Hub name.
  Register Ember with the Hub, so that model pages name the library and show how to load the model.
  The first Ember model there is the [YOLOv1 reproduction](#parallel-work-yolov1-reproduction).

Not in 1.0:

- CTC loss, the margin and ranking losses, LBFGS and 3D convolutions.
- Worker processes for data loading, and more than one GPU.
- `einsum`, and the `linalg`, `fft`, `special`, `distributions`, sparse, complex and
  quantization parts of PyTorch.
- Hooks. They come later, as an optional callback for each node of the tape.

The CPU thread pool needs a Mojo version after 1.2 and does not hold 1.0 back.

## Not planned

- Higher-order derivatives.
- In-place changes to recorded values. This is a rule. There is no version counter. `relu_`
  refuses a value that a backward function reads.
- A fused SGD update in the weight-gradient GEMM. It is faster, but only for plain SGD, and it
  goes around the `Optimizer` interface. All optimizers get the gradient.
- The allocator already reuses buffers across steps.

## Known limits

- Tensor and tape arithmetic broadcast on one device. In-place arithmetic and
  formulas still require equal tensor shapes. Batched products may materialize
  broadcast operands.
- Random factories, one-hot encoding and triangular masks use host storage.
  External gather indices are validated on the host. Keep these operations
  outside GPU graph capture. Ordered selections use a stable insertion sort
  per axis slice, intended for short axes.
- Axis reductions may pack non-contiguous data. Empty sums return zero.
  Other reductions reject empty groups and undefined degrees of freedom.
  `argmax` produces int32 indices.
- Only stride-1 convolutions that keep the image size use the fast im2col.
- `gather_rows` requires CPU tensors. Use `clone()` for recoverable
  copy errors. Mojo requires a non-throwing copy constructor, so `copy()` can
  still terminate on a device failure. Accessing GPU memory through the raw
  CPU `unsafe_ptr()` remains a programming error.
- For GPU-resident labels outside the class range, cross-entropy returns
  infinite loss. Validate labels before upload to catch these errors without
  synchronizing a captured training step.
- A captured step fixes shapes, scalar formula arguments, clipping limits
  and which parameters get a gradient. A different batch size needs its own
  capture. Starting in 0.5.2, SGD and Adam rates can change between replays.
- If a device write fails while a group's numeric optimizer settings change,
  the group's row can be left partly written. Retrying the change restores
  it. Python keeps the previous values until a change succeeds.
- On the GPU, a float32 product on 128 x 128 tiles (1024 x 1024 and larger) is one sum per
  thread over all of K. 1024 x 1024 x 1024 of equal elements is off by 1.1e-5, 3 times
  cuBLAS's error. Smaller products with a long K run in
  [slices](performance/gpu-matmul.md#ordered-slices).
- A single-result formula takes up to eight values in Mojo and seven in Python.
  A formula with two to four results takes up to 12 values in either language.
  Only single-result formulas work on a tape, with up to three Mojo inputs
  or seven Python inputs.
- Starting a parallel region from Python can add overhead. For CPU training, see [the Python guide](getting-started/python.md) for when to use `ember.run`.

- In a captured step, the scalars of a formula keep the values of the capture. An optimizer
  that a user writes as a formula cannot change a scalar from step to step there.
- A formula of `ember.compile` does not broadcast and contains no
  reduction. The first call compiles and caches the formula.
- Compiled formulas can write gradients directly into parameter buffers.
  With seven arguments, accumulating an existing gradient needs another pass.
- CPU parallelism depends on input size and the runtime thread. See [running a CPU training loop](getting-started/python.md).
