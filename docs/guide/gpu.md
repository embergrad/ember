# The GPU

Ember runs tensors, operations and training on a GPU with its own kernels. Each tensor is on
one device: the CPU or one GPU. An operation runs on the device of its tensors, and its result
is on the same device. There is no global setting for the device.

The complete code of this page is in
[`examples/gpu.mojo`](https://github.com/embergrad/ember/blob/master/examples/gpu.mojo).
The [install page](../getting-started/install.md) gives the requirements.

## Devices

```mojo
--8<-- "examples/gpu.mojo:device"
```

`gpu_count()` returns 0 in two cases: Mojo found no GPU when it compiled Ember, or there is no
GPU at run time. A move to a GPU then raises an error. Thus a program that checks `gpu_count()`
also runs on a machine without a GPU. Python compiles Ember again when a GPU
[becomes visible later](../getting-started/python.md#the-first-import-compiles-the-kernel).

## Move tensors

```mojo
--8<-- "examples/gpu.mojo:move"
```

- `to(device)`, `gpu()` and `cpu()` return a copy on the other device. If the tensor is there
  already, they return a view.
- The copy is complete when the call returns. A later change of the source does not change the
  copy.
- A view or a slice of a GPU tensor is on the same GPU.
- The tensor must be contiguous. A copy between two GPUs raises an error: copy to the CPU
  first.
- `Tensor[F32].zeros(shape, device)` and `Tensor[F32].uninitialized(shape, device)` create a
  tensor on a device. `fill`, `copy()` and `cast` run on the device of the tensor.
- `rand()` fills a tensor on the CPU only. Fill the tensor on the CPU, then move it.

Host code cannot read the memory of a GPU tensor. An element access such as `x[0, 0]`,
`load` or `item()` on a GPU tensor stops the process with this message:

```text
host code read a GPU tensor: this operation runs on the CPU only. Copy the tensor with .cpu() first.
```

## Operations

```mojo
--8<-- "examples/gpu.mojo:ops"
```

These operations run on the GPU:

- The elementwise operators `+ - * / **` with a tensor or a scalar, `relu`, `relu_`, `sigmoid`
  and `tanh`.
- [`map`](tensors.md#a-formula-in-one-pass) and `map_`. The formula of the CPU loop becomes one
  GPU kernel without a change.
- `sum` and `sum_rows`.
- `matmul`, `matmul_nt` and their `_into` forms.
- `conv2d` and `max_pool2d`. See [A convolutional network](cnn.md#on-the-gpu).
- Every operation of the tape, `cross_entropy`, `mse`, `SGD`, `Adam`, `RMSprop` and `Adagrad`.

Other operations, such as `gather_rows`, stop the process with a message when they get a GPU
tensor. The tests cover only the float types on the GPU.

All tensors of one operation must be on the same device. The elementwise operators cannot
raise an error, so they stop the process when the devices differ. `matmul` raises an error.

The GPU kernels apply the same formulas as the CPU loops. The results differ only by
rounding, where the two devices add in a different order or call a different math function.
[Elementwise kernels, sums and pooling](../performance/gpu-elementwise.md) gives the
differences.

## Matrix products

```mojo
--8<-- "examples/gpu.mojo:matmul"
```

The [shape rules](matmul.md#shape-rules-of-matmul) are the same as on the CPU. On the GPU the
tensors must be contiguous. A float32 product runs in float32 on Ember's own kernel.
[Matrix product on the GPU](../performance/gpu-matmul.md) describes the kernel.

### TF32

```mojo
--8<-- "examples/gpu.mojo:tf32"
```

`set_float32_matmul_precision("high")` lets float32 products run on the tensor cores in TF32,
as the same setting does in PyTorch. The setting applies to the whole process. `"highest"`,
the default, computes in float32 again.

TF32 rounds each input to 10 bits of mantissa and adds the products in float32. In the example
above, the two results were 509.58154 and 509.57947. The forward pass of a convolution with at least 256 inputs per
output uses TF32 too. [Tensor cores](../performance/gpu-tensor-cores.md#tensor-cores-tf32) has
the numbers.

### bfloat16

```mojo
--8<-- "examples/gpu.mojo:bf16"
```

A product of bfloat16 tensors runs on the tensor cores without a setting. The condition is
that the rows of both operands have a length that is a multiple of 8. Ember widens other
bfloat16 products to float32 and runs them in TF32, which holds each bfloat16 value exactly.

BF16 convolution support depends on the shape, pass and device.
See [GPU profiles](../performance/gpu-tuning.md) for dispatch rules.

[Tensor cores (bfloat16)](../performance/gpu-tensor-cores.md#tensor-cores-bfloat16) has the
numbers. To train in bfloat16, see [Training a network](training.md#in-bfloat16).

## The GPU works in the background

An operation on GPU tensors puts its kernel in the queue of the GPU and returns at once. The
GPU runs the kernels in the order of the queue. Only an operation that needs the result on the
host waits: `to(Device.cpu())`, `cpu()` and `copy_from` between the host and the GPU.

Thus a timer around one operation measures the launch, not the work. To measure the work, copy
a small result to the host before you read the timer:

```mojo
--8<-- "examples/gpu.mojo:timing"
```

For small tensors CPU launch overhead can dominate.
[Step capture](training.md#capturing-the-step) records all launches of a training
step once and replays them with one call.
For larger inputs, [overlap uploads with training](pipeline.md) using
pinned host buffers and a separate transfer stream. For short steps,
[group the transfers](grouped.md) of several mini-batches.

## Training

Create the layers on the GPU and move each batch there. The training guide shows the steps:

- [On the GPU](training.md#on-the-gpu): a model on the GPU and an eager training step.
- [Capturing the step](training.md#capturing-the-step): record a step once and replay it.
- [In bfloat16](training.md#in-bfloat16): compute the step in bfloat16 with float32 parameters.

From Python, [Training on a GPU](../getting-started/python.md#training-on-a-gpu) shows the
same steps.

## Limits

The [known limits](../roadmap.md#known-limits) list what does not run on the GPU. The
[GPU profiles](../performance/gpu-tuning.md) cover the NVIDIA RTX 5060 Ti
(Linux under WSL 2) and A100-SXM4-80GB (Linux).
