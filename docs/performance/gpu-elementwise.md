# Elementwise kernels, sums and pooling on the GPU

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](results.md) for comparisons by GPU and build.

This page describes the elementwise kernels with `map` and the math functions, the sums and
the max pooling. Its numbers are from the machine and the software that the
[overview](gpu-kernels.md) names.

## Elementwise kernels

The elementwise kernels apply the same SIMD formulas as the CPU loops (`add`, `relu`, `sigmoid`,
...), so both devices compute each element the same way. The GPU results differ from the CPU
only where the two call different math functions. In float32 there are two such functions. `**`
uses the standard library's `pow` (up to 38 ulp apart, 2.5e-6 relative). `sigmoid` uses the
library's `exp` on the CPU and Ember's on the GPU ([below](#sigmoid)), up to 4 ulp apart between
-30 and 30. `tanh` is Ember's own formula ([below](#tanh)) and returns the same bits on both
devices in float32 and float64, as `sigmoid` does in float64.

Each thread handles 4 consecutive elements, 16 bytes of float32, in blocks of 256 threads. The
last thread of an odd-sized tensor handles the rest one by one.

The launcher checks the alignment of the pointers. If all of them are aligned to 16 bytes, as
new GPU buffers are, it launches the kernel version compiled with that alignment. Each thread
then reads each input with one 16-byte load (`ld.global.v2.b64` in the PTX). Without that
guarantee the compiler must assume 4-byte alignment and splits each vector into four 4-byte
loads. Views at another address, such as a slice from the second element, use that version.

### map

`ember.ops.map` compiles a formula of the caller into one kernel, `_formula_kernel`. A
formula of many operations then reads each input once, instead of one kernel and one
temporary tensor per operation.

The kernel is the same for every formula shape. It takes up to eight values, and two
compile-time parameters say how many there are and which of them are scalars. The addresses of
the tensors arrive as one vector of eight 64-bit integers, and the scalars as one vector of
eight elements. Thus the arguments do not depend on the count.

A compile-time loop over the values emits a load of 4 elements for each tensor and a broadcast
for each scalar. The formula runs on the result. For one tensor this is the code of
`_unary_kernel`. The CPU loop, `formula` in `ember.kernels.cpu.elementwise`, is built the same
way.

More inputs do not cost throughput. A sum of the inputs for 16,777,216 float32 elements:

| Input tensors | Time | Memory read and written |
| ------------: | ---: | ----------------------: |
| 1 | 365 µs | 367 GB/s |
| 2 | 521 µs | 386 GB/s |
| 3 | 692 µs | 388 GB/s |
| 5 | 1,016 µs | 396 GB/s |

The table has GELU in its tanh form, written as nine tensor operations and as one formula. The
unit is microseconds per call for float32 (the best of 12 rounds, with PyTorch 2.15 beside it):

| Elements | Ember, operators | Ember, `map` | PyTorch, operators | `F.gelu(approximate="tanh")` | `torch.compile` of the operators |
| -------- | ---------------: | -----------: | -----------------: | ---------------------------: | -------------------------------: |
| 16,777,216 | 3,758 | 363 | 3,806 | 369 | 366 |
| 1,048,576 | 70.0 | 7.8 | 74.9 | 8.8 | 11.1 |
| 65,536 | 52.3 | 6.0 | 64.5 | 6.4 | 10.9 |

The large tensor is bound by memory. The nine operations read or write its 64 MB 22 times, and
the formula twice. 0.36 ms for 128 MB is the 350 GB/s that `add` reaches. The small ones are
bound by the launches, 9 against 1. The fused kernel is as fast as the one Inductor generates
for PyTorch, without a compiler at run time. Mojo compiles the formula with the program.

The same on the CPU (Ryzen 7 9850X3D), where `map_` writes into its input:

| Elements | Ember, operators | Ember, `map` | Ember, `map_` | PyTorch, operators | `F.gelu(approximate="tanh")` | `torch.compile` |
| -------- | ---------------: | -----------: | ------------: | -----------------: | ---------------------------: | --------------: |
| 16,777,216 | 21,865 | 2,338 | 550 | 83,307 | 9,882 | 10,076 |
| 1,048,576 | 548 | 74.9 | 70.3 | 4,321 | 136 | 153 |
| 65,536 | 29.9 | 8.9 | 14.5 | 55.1 | 9.4 | 13.0 |

For 16.8 million elements, `map` spends three quarters of its time on the new 64 MB tensor. The
first write to each of its pages is a page fault. That time depends on the layout of the heap:
the [fused formulas experiment](../experiments/fused.md) measured 1,343 µs for the same call.

`map` is eight functions, one for each count of values, in front of the one kernel. A single
function with a variable argument list did not compile in Mojo 1.2, for two reasons. The type of
the formula depends on the count. Mojo does not match a parameter whose type depends on the
length of an inferred argument list (`cannot be converted`). A list of types also cannot stand
before the `//` that makes the formula the first parameter.

### Several outputs

`map_` also takes a formula with two to four results and writes them into its first
tensors. The kernel is `_formulas_kernel`. It differs from `_formula_kernel` in two
points. The formula returns its results as an array. The outputs are the first addresses of
the address vector, so the kernel has no argument for them. The two vectors have 16 places,
because a SIMD vector needs a power of two. `map_` takes up to 12 values.

A thread loads all its values before it stores a result. A result can therefore use the old
elements of every output. For the same reason the outputs must not share memory: `map_`
compares their address ranges and raises an error.

An AdamW step for 16,777,216 parameters reads four tensors and writes three. As three
formulas, one for each tensor, it was three kernels that read and wrote ten tensors: 1.75 ms.
As one formula it takes 1.27 ms. One kernel of `torch.compile` takes 1.28 ms, and the in-place
calls of `torch.optim` take 3.22 ms. The [fused formulas
experiment](../experiments/fused.md) has this and seven other formulas.

An optimizer that a user writes as one formula is as fast as a built-in one. The experiment
compares `Adam.step()` with [Adam as a formula](../experiments/fused.md#an-optimizer-as-a-formula)
of ten values. On the GPU both take 1.27 ms for 16,777,216 parameters. At 65,536 parameters the
formula takes 6.4 µs and `Adam.step()` 13.3 µs, because the built-in step is two launches.

`map` with such a formula uses the same kernel and returns new tensors. It makes one tensor
for each result and puts their addresses in the first places of the address vector. The
values come after them. Each of the first places has the bit of a scalar, so the kernel does
not read the new memory. A formula of 12 values and four results fills the 16 places.

The functions with several results are 66. `map_` has 30: two to four results, for each
count of values from the count of results to 12. `map` has 36: two to four results, for 1
to 12 values. `scripts/gen_map_outputs.py` writes them into `ember/ops/map.mojo`.

This count has a cost at compile time. At the first use of `map` or `map_` in a program, the
compiler checks the body of each function of that name. The call of the kernel in the body
is the cost, 3 to 9 ms for each function. The docstrings and the helper functions cost
nothing. More calls add nothing, and a program that uses neither name pays nothing.

The Quickstart example uses both names. Each time below is the mean of five builds after
the first build.

| Functions with several results | Build |
| ------------------------------ | ----: |
| 1, the function that the example calls | 2.72 s |
| 21: `map_` with two and three results | 2.90 s |
| 30: also `map_` with four results | 2.99 s |
| 66: also `map` with two to four results | 3.23 s |

A formula of `ember.compile` does not pay this cost. The module that `ember.compile` writes
has the body of `map` in it and does not use the name. When the module called `map` and
`map_`, with the 21 functions of two and three results, the first call of a formula took
4.94 to 5.24 s. It takes 4.72 to 4.95 s now.

### tanh

`tanh` does not call the standard library's. Against a 120-bit reference (200,000 values from
-9.5 to 9.5 and magnitudes down to 1e-6, and every float32 from 7.5 to 9.5), the library's
was:

| Library `tanh` | Largest error | Also |
| -------------- | ------------: | ---- |
| CPU, float32 | 5.5 ulp | Results up to 1.0000002 between 8 and 9. A NaN returns 1. |
| CPU, bfloat16 | 4 ulp | Results beyond 1. A NaN and 20 return 0.996. 3 ns per element. |
| CPU, float64 | 2.5 ulp | A NaN returns 1. |
| GPU, float32 | 128 ulp | 1.1e-5 relative. |
| GPU, bfloat16 | 1 ulp | |
| GPU, float64 | 1.2e9 ulp | Float32 accuracy: 1e-7 relative, and 0.99999998 at 20. |

A NaN that returns 1 hides a diverged step: the activations after it look saturated.

The formulas in `ember/kernels/cpu/activation.mojo`, on both devices:

- **float32:** the quotient of two polynomials in x² that Eigen uses (degree 13 over degree 6).
  The leading coefficient is the same above and below, so that a tiny x returns itself. The
  quotient first rounds to 1 at 7.932197 and exceeds 1 further out. Thus two selects hold x at
  that value (a minimum would replace a NaN), and larger inputs return exactly 1 or -1. 4.8 ulp
  at most.
- **bfloat16 and float16:** in float32, 0.5 ulp. The CPU uses the formula above. The GPU uses
  the library's float32 `tanh`, whose 128 ulp are 0.002 ulp of bfloat16.
- **float64:** -m / (m + 2) with m = expm1(-2 |x|), which loses nothing near 0. With
  -2 |x| = k ln 2 + r, m = 2^k (exp(r) - 1) + (2^k - 1), and exp(r) - 1 is r times a polynomial
  of degree 12. 2.6 ulp at most.

PyTorch's is closer in float32: 0.5 ulp on the CPU and 1.8 on the GPU (1.4 in float64).

The time of one call in µs (best of 300 rounds of 10), before and after:

| | Elements | Before | After | PyTorch |
| --- | ---: | ---: | ---: | ---: |
| CPU, float32 | 65,536 | 5.3 | 5.3 | |
| CPU, float32 | 1,000,000 | 24.5 | 24.6 | 236 |
| CPU, bfloat16 | 65,536 | 195 | 6.2 | |
| CPU, bfloat16 | 1,000,000 | 777 | 27 | 165 |
| CPU, float64 | 65,536 | 79 | 29 | |
| CPU, float64 | 1,000,000 | 313 | 119 | |
| GPU, float32 | 4,000,000 | 19.5 | 19.1 | 84 |
| GPU, float32 | 16,000,000 | 350 | 350 | 350 |
| GPU, bfloat16 | 4,000,000 | 12.5 | 12.1 | 11.7 |
| GPU, float64 | 65,536 | 14.6 | 19.0 | 14.0 |
| GPU, float64 | 4,000,000 | 480 | 758 | 452 |
| GPU, float64 | 16,000,000 | 1,886 | 2,995 | 1,991 |

Float64 on the GPU takes 1.5 times PyTorch's time. Before, it was as fast and wrong from the 8th
digit on.

### sigmoid

`sigmoid` was 1 / (1 + exp(-x)) with the standard library's `exp`. Against the same reference,
for inputs from -100 to 100 (-740 to 40 in float64) whose result is not subnormal:

| Library `exp` in `sigmoid` | Largest error | Also |
| -------------------------- | ------------: | ---- |
| CPU, float32 | 5.2 ulp | At -85. 2.1 within -9.5 to 9.5. A NaN returns 0. |
| CPU, bfloat16 | 2 ulp | A NaN returns 0. |
| CPU and GPU, float64 | 2.6 million ulp | At -706. 43,000 (4.8e-12 relative) at -11.8. A NaN returns 0. |
| GPU, float32 | 60 ulp | At -84.6. 12 at -11. The error grows with \|x\|. |
| GPU, bfloat16 | 2 ulp | |

On the CPU the library's `exp` returns infinity for a NaN, so `sigmoid` returned 0: a diverged
step looked like a layer of zeros.

Now:

- **float32 on the GPU:** Ember's `exp`, which is 2^k exp(r) with -x = k ln 2 + r. The value ln
  2 is in two parts so that k times the first is exact (with one part the error grows with
  \|k\|, as above). The polynomial of Cephes' `expf` gives exp(r). 2.4 ulp, the same as PyTorch
  on the CPU (3.0 on the GPU).
- **float32 on the CPU:** the library's `exp`, 5.2 ulp: Ember's is 4% slower there.
- **bfloat16 and float16:** in float32 with the library's `exp`, whose errors round away:
  0.5 ulp, and a third faster on the CPU than in 16 bits.
- **float64:** Ember's `exp` with the Taylor series to degree 13: 2.0 ulp, the same bits on
  both devices and the same error as PyTorch.
- **A NaN** is put back with a select on `x.eq(x)`. `x.ne(x)` does not find it: Mojo's `ne` is
  an ordered comparison, false for a NaN.

The exact result is subnormal below -87.3 in float32 and -708.4 in float64. There the result is
0 at the latest from -88.4 and -709.8, as before and as in PyTorch.

The time of one call in µs, before and after:

| | Elements | Before | After | PyTorch |
| --- | ---: | ---: | ---: | ---: |
| CPU, float32 | 65,536 | 6.9 | 7.0 | 6.9 |
| CPU, float32 | 1,000,000 | 30.7 | 31.0 | 32.7 |
| CPU, bfloat16 | 65,536 | 14.2 | 9.5 | 9.5 |
| CPU, bfloat16 | 1,000,000 | 57.7 | 39.8 | 38.5 |
| CPU, float64 | 65,536 | 22.0 | 22.6 | 15.3 |
| CPU, float64 | 1,000,000 | 90.5 | 89.1 | 76.8 |
| GPU, float32 | 1,000,000 | 8.6 | 8.6 | |
| GPU, float32 | 4,000,000 | 18.9 | 20.9 | 86.7 |
| GPU, float32 | 16,000,000 | 349 | 349 | 352 |
| GPU, bfloat16 | 4,000,000 | 12.4 | 12.5 | 14.1 |
| GPU, float64 | 4,000,000 | 604 | 625 | 511 |
| GPU, float64 | 16,000,000 | 2,470 | 2,470 | 2,090 |

Float32 on the GPU is 10% slower at 4 million elements. There the input and the output just fit
the GPU's L2 cache, and the kernel does not wait for memory. The other sizes are unchanged.

### log

A `map` formula can call the `log` of `std.math`. Against `log` in float64, rounded to
float32, over every 499th normal float32 value from the smallest to the largest:

| `log` in a formula | Largest error | Also |
| ------------------ | ------------: | ---- |
| Library, CPU | 0.87 ulp | It does not get faster with threads: see below. |
| Library, GPU | 40,407 ulp | At 1.000027. The result is right to an absolute 7e-8, so the error grows as the result approaches 0. A subnormal input returns -infinity. |
| `activation.log`, CPU and GPU | 0.76 ulp | |

`ember.kernels.cpu.activation.log` is Cephes' `logf` on SIMD vectors. It writes x = 2^e m with m
between sqrt(1/2) and sqrt(2), and uses a polynomial of degree 8 in m - 1. It adds e times ln(2)
in two parts, the first with 9 bits, so that it is exact. A subnormal input has no exponent
field to read, so the function multiplies it by 2^23 first.

Selects at the end give -infinity for 0, a NaN for a negative number, and keep infinity and
NaNs. Float64 uses the library, and the 16-bit types are computed in float32. `ember.compile`
writes this function for `np.log`.

Microseconds for one `map` call with `log` alone, float32:

| | Elements | Library `log` | `activation.log` |
| --- | ---: | ---: | ---: |
| CPU, 1 thread | 65,536 | 17.7 | 16.0 |
| CPU, 1 thread | 262,144 | 72.5 | 65.4 |
| CPU, 2 tasks | 524,288 | 289 | 102 |
| CPU, 4 tasks | 1,048,576 | 291 | 103 |
| CPU, 8 tasks | 2,097,152 | 304 | 156 |
| GPU | 65,536 | 6.4 to 13.1 | 7.1 to 7.3 |
| GPU | 16,777,216 | 386 | 384 |

The library's `log` is vectorized on the CPU, 0.27 ns per element on one thread. But two tasks
take four times as long as one thread takes for half the elements. The library's `exp` and
`log1p` scale with the tasks (1,048,576 elements: 61 µs and 131 µs), so the cause is in that
`log`. Nobody searched for it. On the GPU both are bound by memory.

The CPU worker threads treat subnormal numbers as zero, also for the library's functions. `log`
of a subnormal number is -infinity in a loop that runs as tasks, and -87.3 on the calling
thread.

A second attempt, `log1p` as `log(u) x / (u - 1)` with u = 1 + x, was 2.3 ulp off. The
library's `log1p` is within 0.78 ulp on both devices and as fast, so formulas use it.

## Sum

`sum_all` adds all elements in two kernels and uses no atomics, so the result is the same on
every run.

1. Up to 1024 blocks of 256 threads go through the input in steps of the whole grid. Each block
   adds its threads' totals with `block.sum` (from `max.gpu.primitives.block`) and writes one
   Float64 partial sum.
2. One block adds the partial sums and writes the result in the tensor's type.

It accumulates in Float64 like the CPU `sum_all`, which adds blocks of 65,536 elements on all
cores and then the block sums in order. To add every element in Float64 took 217 µs for 16.8
million floats, against 170 µs for PyTorch, which adds in Float32. Each Float64 add, slow on a
consumer GPU, waited for the one before, and the next load waited with it. So each thread now
loads 4 vectors at once (16 elements), adds them in Float32 and adds that to its Float64 total.
That takes 172 µs, and the Float32 rounding never covers more than 4 terms, however large the
tensor. The result still matches the CPU exactly in the tests.

## Column sums

`sum_rows` adds the rows of a 2D tensor, which is the gradient of a bias. One thread per column
reads down the rows, so neighbouring threads read neighbouring addresses. With only 128 columns
that leaves 128 threads for the whole GPU, and the first version took 10 ms for 131,072 rows.

So the rows are split into chunks of at least 64 rows, enough chunks to give about 65,536
threads. The first pass writes one row of partial sums per chunk, and a second pass of the same
kernel adds those rows. That brought it to 190 µs. The order of the additions differs from the
CPU, so the results differ by rounding: 1.2e-5 relative over 131,072 rows.

The gradient of a bias in a training step has as many rows as the batch. Thus one kernel does it
for up to 2048 rows. Each block takes 32 columns. Its 8 warps each add every eighth row, then
add their 8 sums in shared memory in a fixed order. For a [256 x 128] gradient with cold caches,
that takes 6.4 µs, against 8.8 µs for the two kernels.

## Max pooling

The forward kernel has one thread per output element. It reads its window and keeps the
largest value.

The backward pass sends each output gradient to the position of its window's maximum. Like the
CPU version, it finds that maximum again from the input and keeps no indices from the forward
pass. That saves an index tensor per pooling layer. With ties it picks the first maximum in
row-major order, the same rule as the CPU, so both devices give the same result.

- **Windows that do not overlap.** The stride is at least the window size, as in the usual 2 x 2
  pooling. One thread per window writes the gradient to the maximum and 0 to the rest of the
  window. Thus the kernel writes every input element once. If the windows do not cover the whole
  input, the kernel first sets the gradient to 0.
- **Overlapping windows.** One thread per input element adds the gradients of every window whose
  maximum it is. That reads each window several times, so Ember uses it only when needed.

The first backward version used the overlapping form for every case and reached 114 GB/s. The
per-window version reaches 370 GB/s.
