# The GPU

Ember runs tensors, operations and training on a GPU with its own kernels. Each tensor is on
one device: the CPU or one GPU. An operation runs on the device of its tensors, and its result
is on the same device. There is no global setting for the device.

The complete code of this page is in
[`docs/snippets/gpu.mojo`](https://github.com/nico-byte/ember/blob/master/docs/snippets/gpu.mojo).
The [install page](../getting-started/install.md) gives the requirements.

## Devices

```mojo
--8<-- "docs/snippets/gpu.mojo:device"
```

`gpu_count()` returns 0 in two cases: Mojo found no GPU when it compiled Ember, or there is no
GPU at run time. Ember then compiles none of its GPU code, and a move to a GPU raises an
error. Thus a program that checks `gpu_count()` also runs on a machine without a GPU.

## Move tensors

```mojo
--8<-- "docs/snippets/gpu.mojo:move"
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
--8<-- "docs/snippets/gpu.mojo:ops"
```

These operations run on the GPU:

- The elementwise operators `+ - * / **` with a tensor or a scalar, `relu`, `relu_`, `sigmoid`
  and `tanh`.
- [`map`](tensors.md#a-formula-in-one-pass) and `map_`. The formula of the CPU loop becomes one
  GPU kernel without a change.
- `sum` and `sum_rows`.
- `matmul`, `matmul_nt` and their `_into` forms.
- `conv2d` and `max_pool2d`. See [A convolutional network](cnn.md#on-the-gpu).
- Every operation of the tape, `cross_entropy`, `mse`, `SGD` and `Adam`.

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
--8<-- "docs/snippets/gpu.mojo:matmul"
```

The [shape rules](matmul.md#shape-rules-of-matmul) are the same as on the CPU. On the GPU the
tensors must be contiguous. A float32 product runs in float32 on Ember's own kernel.
[Matrix product on the GPU](../performance/gpu-matmul.md) describes the kernel.

### TF32

```mojo
--8<-- "docs/snippets/gpu.mojo:tf32"
```

`set_float32_matmul_precision("high")` lets float32 products run on the tensor cores in TF32,
as the same setting does in PyTorch. The setting applies to the whole process. `"highest"`,
the default, computes in float32 again.

TF32 rounds each input to 10 bits of mantissa and adds the products in float32. In the example
above, the two results were 509.58154 and 509.57947. A 4096 x 4096 x 4096 product takes 25 %
less time than in float32. The forward pass of a convolution with at least 256 inputs per
output uses TF32 too. [Tensor cores](../performance/gpu-tensor-cores.md#tensor-cores-tf32) has
the numbers.

### bfloat16

```mojo
--8<-- "docs/snippets/gpu.mojo:bf16"
```

A product of bfloat16 tensors runs on the tensor cores without a setting. The condition is
that the rows of both operands have a length that is a multiple of 8. Ember widens other
bfloat16 products to float32 and runs them in TF32, which holds each bfloat16 value exactly.

A bfloat16 convolution with a kernel 3 columns wide and stride 1 also runs on the tensor cores
in bfloat16, forward and backward. Ember widens the other bfloat16 convolutions.

A 4096 x 4096 x 4096 product in bfloat16 takes 63 % less time than in float32.
[Tensor cores (bfloat16)](../performance/gpu-tensor-cores.md#tensor-cores-bfloat16) has the
numbers. To train in bfloat16, see [Training a network](training.md#in-bfloat16).

## The GPU works in the background

An operation on GPU tensors puts its kernel in the queue of the GPU and returns at once. The
GPU runs the kernels in the order of the queue. Only an operation that needs the result on the
host waits: `to(Device.cpu())`, `cpu()` and `copy_from` between the host and the GPU.

Thus a timer around one operation measures the launch, not the work. To measure the work, copy
a small result to the host before you read the timer:

```mojo
--8<-- "docs/snippets/gpu.mojo:timing"
```

On the test machine, the call of this 2048 x 2048 x 2048 product returned after 30 to 39 µs
in three runs. The result was ready after 1.2 to 1.8 ms.

Each launch costs the CPU about 6 µs. For small tensors the launches take longer than the
kernels. [Step capture](training.md#capturing-the-step) records all launches of a training
step once and replays them with one call.

## Training

Create the layers on the GPU and move each batch there. The training guide shows the steps:

- [On the GPU](training.md#on-the-gpu): a model on the GPU and an eager training step.
- [Capturing the step](training.md#capturing-the-step): record a step once and replay it.
- [In bfloat16](training.md#in-bfloat16): compute the step in bfloat16 with float32 parameters.

From Python, [Training on a GPU](../getting-started/python.md#training-on-a-gpu) shows the
same steps.

## Limits

The [known limits](../roadmap.md#known-limits) list what does not run on the GPU. The only
tested GPU is an NVIDIA RTX 5060 Ti (Linux under WSL 2).
