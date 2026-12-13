# How the GPU kernels work

See [GPU tuning and profiles](gpu-tuning.md) for kernel selection, measured
profile changes and instructions for testing a new device.
See [benchmark results](results.md) for versioned training comparisons.

Ember's GPU kernels are its own Mojo code. They use the low-level GPU API that ships with Mojo
(`max.gpu`: launches, thread indices, block primitives). They do not use Modular's kernel
libraries (`max.algorithm`, `linalg`, `nn`), so you can read and tune every kernel here. That
includes the matrix product and the convolution. The [history](../history.md#the-gpu-backend)
gives the plan of the work.

The historical kernel studies linked below used an NVIDIA RTX 5060 Ti (Blackwell, sm_120, 16 GB, 448 GB/s)
under WSL 2. The software is Mojo 1.2 and PyTorch 2.15 (CUDA 13.2).

This page describes how an operation becomes a kernel launch. The other pages describe the
kernels:

| Page | Contents |
| ---- | -------- |
| [Elementwise kernels, sums and pooling](gpu-elementwise.md) | The elementwise kernels, `map`, the math functions `tanh`, `sigmoid` and `log`, the sums and max pooling. |
| [Matrix product](gpu-matmul.md) | The tiled kernel, its pipeline, the tile sizes, split K and ordered slices. |
| [Tensor cores](gpu-tensor-cores.md) | Products in TF32 and in bfloat16, and convolutions in bfloat16. |
| [Convolution](gpu-conv.md) | Convolutions as matrix products, and direct kernels for few channels. |
| [Training](gpu-training.md) | The kernels of a training step, step capture and mixed-precision training. |
| [Speed against PyTorch](gpu-speed.md) | How the kernels were measured, and the tables. |
| [What was tried and not used](gpu-dead-ends.md) | Ideas that were tested and dropped, with their results. |

The source files:

| File | Contents |
| ---- | -------- |
| [`ember/tensor/device.mojo`](https://github.com/nico-byte/ember/blob/master/ember/tensor/device.mojo) | `Device`: `cpu` or `gpu:i`, and `gpu_count()`. |
| [`ember/tensor/_gpu.mojo`](https://github.com/nico-byte/ember/blob/master/ember/tensor/_gpu.mojo) | One shared `DeviceContext` per GPU. |
| [`ember/kernels/gpu/elementwise.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/elementwise.mojo) | Unary, binary and tensor-scalar kernels. |
| [`ember/kernels/gpu/reduce.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/reduce.mojo) | `sum_all` and `sum_rows`. |
| [`ember/kernels/gpu/pool.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/pool.mojo) | Max pooling, forward and backward. |
| [`ember/kernels/gpu/gemm.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/gemm.mojo) | The tiled matrix product, its operand types and its tile sizes. |
| [`ember/kernels/gpu/conv.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/conv.mojo) | Convolutions as matrix products, and direct kernels for few channels. |
| [`ember/kernels/gpu/train.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/train.mojo) | The small kernels of a training step: bias rows, scaling by a GPU value, SGD, Adam, cross-entropy. |
| [`ember/tensor/capture.mojo`](https://github.com/nico-byte/ember/blob/master/ember/tensor/capture.mojo) | `capture`: record a step once and replay it. |

## From an operation to a kernel

A tensor's buffer records its device. On the GPU it holds a `DeviceBuffer` instead of host
memory. An operation such as `relu(x)` checks the device of `x`. On the CPU it runs the SIMD
loop. On the GPU it allocates the output on the same GPU and calls a launcher such as
`ember.kernels.gpu.elementwise.unary`.

Each GPU has one `DeviceContext`, created on first use and shared by all tensors on that GPU.
Creating one costs about a hundred milliseconds. Mojo 1.2 has no global variables, so the
contexts live in a `_Global` of the standard library. A context owns one stream: launches and
allocations are queued on it in order and return at once. Only operations that need the result
on the host wait, such as `Tensor.to(Device.cpu())` or `item()`.

## Compiling and launching

Kernels are compiled ahead of time, when Ember itself is compiled. Each kernel is a Mojo
function with compile-time parameters, and every combination that Ember uses becomes its own
compiled kernel. For example, `_binary_kernel[dtype, aligned, f]` exists once for each element
type, each formula (`add`, `mul`, ...) and each alignment case. Mojo compiles each one to PTX
and then, with NVIDIA's `ptxas`, to machine code for the GPU.

All GPU code sits behind `comptime if has_accelerator()`. Where Mojo finds no GPU, as in CI and
on macOS, Mojo compiles none of it. A GPU operation then raises an error that says so.

A launch is `ctx.enqueue_function[kernel](arguments, grid_dim=..., block_dim=...)`. The context
loads each compiled kernel on its first launch and keeps it, so later launches only look it up.
A launch with a small grid costs about 6 µs, of which the allocation of the output takes
0.35 µs. That is a limit for small tensors: PyTorch measured the same 7 to 8 µs per small
operation on this machine.

### Why the compiled kernels are not cached by Ember

The Mojo documentation describes a second way to launch: compile a kernel once with
`ctx.compile_function[kernel]()`, keep the returned `DeviceFunction` and launch it again with
`ctx.enqueue_function(compiled, ...)`. That skips the lookup. On this machine it saved 0.5 to
1 µs per launch (5.5 to 7.3 µs instead of 6.4 to 7.5 µs). Ember cannot use it yet, because
Mojo 1.2 cannot express where to keep the compiled kernels:

1. **A cache needs a slot per kernel.** Each compiled kernel has its own type,
   `DeviceFunction[kernel, argument_types]`, so one list cannot hold them all. Without global
   variables, each kernel needs its own `_Global`, named by
   `std.reflection.get_linkage_name[kernel]()`. That part works: the name is unique for each
   combination of parameters.
2. **The `capturing` mark spreads to the cache.** `compile_function` takes only a kernel whose
   type is marked `capturing`, a function that may use variables from around it. A function
   generic over a kernel of that type is then itself treated as capturing, and that includes
   the function that creates the empty cache. `_Global` refuses a capturing function for that
   job, because it calls it later, when captured variables may no longer exist.
3. **The argument types do not match.** Declaring the kernel parameter without `capturing`,
   which Ember's kernels are, satisfies `_Global`, but then `compile_function` rejects the
   kernel. It declares the list of argument types with a parameter that refers to itself
   (`declared_arg_types: TypeList[declared_arg_types.values]`). Code outside the standard
   library cannot write that. Mojo does not treat the nearest form that such code can write,
   `TypeList[_]`, as the same type.

One cache for all kernels would need to store the compiled kernels as untyped handles. It would
cast them back with unsafe bitcasts of a private type, which any Mojo update could break
silently. That is not worth under 1 µs per launch. Capturing a whole training step and replaying
it (step 5 of the roadmap) removes the cost of every launch, the lookup included.
