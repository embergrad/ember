# Training on the GPU

A training step runs on the GPU when its layers are created there, e.g.
`Linear[F32](784, 128, device=Device.gpu())`. Ember draws the weights on the CPU, from the same
random numbers as for a layer on the CPU, and copies them. The tape allocates each gradient on
the device of its value, and each backward function dispatches on the device of its tensors. The
kernels that matrix products and convolutions do not cover are in `train.mojo`:

| Kernel | Used by |
| ------ | ------- |
| `add_rows` | The bias of `linear`, `add` with a row, and `Linear.forward`. |
| `scale`, `fill_scaled` | Backward functions that scale by the gradient of a loss: `cross_entropy`, `mse`, `sum`, `mean`. |
| `axpy`, `sgd_count`, `sgd_momentum` | `SGD.step`. |
| `adam_count`, `adam_update` | `Adam.step`. |
| `rmsprop_update` | `RMSprop.step`, which also counts the step in the same launch. |
| `adagrad_count`, `adagrad_update` | `Adagrad.step`, in `adagrad.mojo`. `adagrad_count` advances the step count of each parameter with a gradient and computes its rate `lr / (1 + (t - 1) * lr_decay)` in Float64, from a Float64 table of `lr` and `lr_decay`. |
| `cross_entropy` | The softmax cross-entropy and its gradient, one warp per row, labels in an `int32` tensor. |

None of them reads, on the host, a value that changes from step to step. The gradient of the
loss stays a one-element tensor on the GPU, and `scale` reads it when it runs. Adam keeps ten
Float64 values per parameter on the GPU: the step count, the step size `lr / (1 - beta1**step)` and
the correctly rounded square root of `1 - beta2**step` computed from it,
the decoupled decay factor `1 - lr * weight_decay`, and for each beta its power at the last counted
step in double-double with the beta it was computed for. `adam_count` advances those of the
parameters with a gradient before the updates, one double-double multiplication per beta, and
rounds the power with Ziv's test. It recomputes a power by squaring when a beta changes or after a
restore, and exactly in the rare cases the test cannot decide, from a Float64 table of the group settings as the
caller gave them. `adam_update` reads betas, epsilon, weight decay, and `1 - beta1` and
`1 - beta2` computed on the host, from a float32 table. The kernels read both
tables on the GPU, so changing settings between replays needs no recapture. So a step gives the same results run eagerly
or replayed from a capture, which `test/mojo/training_gpu_test.mojo` checks with SGD and Adam.

With the same start, the losses on the GPU match the CPU to 1e-6 over the steps of the tests,
and the weights to 3e-7.

## Step capture

`capture(device, body)` runs the body of a step once, while the GPU context records its work in a CUDA graph.

`StepGraph.replay()` submits the graph with one call. The first replay executes the recorded step for the first time.

Ember's operations do not know about the capture. While the body runs, `gpu_context`
returns the recording context instead of the GPU's own: every launch, copy and allocation goes
into the graph. A replay repeats that GPU work with the same addresses:

- Buffers allocated during the recording belong to the graph. Freed ones are not handed to other
  tensors afterwards. A test showed this: a buffer allocated and dropped during the recording
  kept its address free while new buffers were allocated between replays.
- Memory from before the recording that the step uses stays alive with the graph: the
  parameters, their gradients, the optimizer state, the inputs. Each time GPU code takes the
  address of a tensor during the recording, the graph gets a share of that tensor's memory.
  Before this, the graph had only the addresses. Mojo destroys a value after its last use.
  Thus a model that the code did not use after `capture` went away at once, and the next new
  GPU tensor got its memory. Each replay then wrote weights into that tensor: a data set made
  after the capture gave an infinite loss at the second step.
- The inputs are tensors created before the capture. `copy_from` overwrites them between
  replays. The step copies the loss to a tensor that was also created before.
- The host code of the body, including the tape's bookkeeping, runs only once. What it
  decided is fixed, including shapes, kernel choices and scalar arguments to
  compiled formulas. From 0.5.2, SGD and Adam read their group learning rates
  from device memory. The next replay sees any updates made via the
  [optimizer setters](../guide/training.md#parameter-groups-and-gradient-clipping).
- Copies between the host and the GPU raise an error during the recording, since they would
  wait for the GPU: `to`, `cpu`, and `copy_from` with a host tensor.

Host copies synchronize before the caller can reuse its source buffer. For a captured loop, keep inputs on the device when possible.

A data set that is on the GPU costs the least. A copy between two tensors on the same GPU does
not wait, and a contiguous slice of the data set is a valid source. Here `x`, `labels` and
`graph` are those of the captured step in [Training a network](../guide/training.md):

```mojo
--8<-- "examples/training_gpu.mojo:dataset"
--8<-- "examples/training_gpu.mojo:batches"
```

## Mixed-precision training

`Tape[DType.bfloat16]` computes a step in bfloat16, as `torch.autocast` does. The model, its
gradients and the optimizer stay in float32. A float32 `Module` runs on this tape without
changes: its layers call `Tape.param_cast`, which adds a float32 parameter as a bfloat16 copy,
rounded to nearest by a cast kernel queued on the stream. At the end of the backward pass the
tape widens the bfloat16 gradient and writes it, or adds it, to the parameter's float32
gradient. A parameter that a step uses more than once, such as a tied weight, enters the tape
once: its contributions add in bfloat16, and the tape widens their sum. Separate backward
passes add in float32. Products and convolutions sum in float32, as do the reductions:
`sum_rows` (the bias gradient of `linear`), `channel_sums` (that of `conv2d`), and the softmax
of the cross-entropy.

The tape is of one type, so the casts happen as values enter it. In PyTorch, autocast picks a
type per operation, and keeps the softmax of the loss in float32. In Python, `Tape("bfloat16")`
uses `param_cast` for every parameter, and casts inputs and the values it returns.

The optimizers can also hold 16-bit parameters themselves (`SGD[DType.bfloat16]`). They then
keep a float32 master copy of each, update it, and round it into the parameter. Their state,
settings and Adam's moments are float32 for 16-bit parameters. The reason is that
`beta2 = 0.999` rounds to 1 in bfloat16. That makes `1 - beta2` zero, and Adam's denominator and
its first step NaN.

With the same start, 3 steps of the test network in bfloat16 give losses within 2% of float32,
and SGD weights within 0.02. Captured and eager bfloat16 steps agree to 1e-6
(`test/mojo/training_gpu_test.mojo`). Adam moves a weight by up to the learning rate per step,
whatever the size of its gradient. Thus the test compares its weights by their mean difference.
That is 0.0009 after the 3 steps, 6% of how far they moved, against 0.012 with the gradients of
wrong labels. `test/mojo/bfloat16_test.mojo` checks three things:

- the products, vector products, channel sums and convolution gradients of a batch on the CPU,
- every tape operation in bfloat16 on both devices against float32 (the limit is 2.5% of a
  tensor's largest element, and the worst case is 0.9%),
- `SGD` and `Adam` on bfloat16 parameters, whose weights after 50 steps are those of the float32
  run, rounded.
