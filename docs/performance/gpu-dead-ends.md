# What was tried and not used on the GPU

Each row is an idea that was tested and its result. The numbers are from the machine and the
software that the [overview](gpu-kernels.md) names.

| Idea | Result |
| ---- | ------ |
| `elementwise` from `max.algorithm`, as the Mojo documentation shows it | As fast as Ember's kernels on large tensors and slightly faster on small ones. But it is Modular's kernel, not Ember's. Not used, so the kernels stay under Ember's control. |
| `load[read_only=True]` from `max.gpu.memory` | On a single float32 it produces PTX that `ptxas` rejects. On 16-byte loads it compiles to the same plain `ld.global` as before, not the read-only `ld.global.nc`. |
| `eviction_policy=CacheEviction.EVICT_FIRST` on loads | No measurable change on a 16.8-million-element add. |
| 144 to 4096 blocks in the first pass of `sum` | No measurable change. |
| Compiling each kernel once with `compile_function` | Not expressible in Mojo 1.2. See [Compiling and launching](gpu-kernels.md#why-the-compiled-kernels-are-not-cached-by-ember). |
| Capping the registers of the GEMM kernel for more warps per multiprocessor | Of three ways to set a cap, two crashed the compiler or were ignored. The third (`MAX_THREADS_PER_BLOCK` metadata) worked. But below the 246 registers that the large tile needs, it spilled: 69 million cycles instead of 21 million on 4096 x 4096. |
| 32-bit offsets for the copies | Slower than 64-bit ones. |
| One pointer and a stride per thread for the k-contiguous copies | No fewer registers, 7% slower on 4096 x 4096. |
| 5 stages for the large tile | One block per multiprocessor instead of two. |
| Each element's address computed before each copy, for convolutions | Slower than staging the tiles in registers. Replaced by `PIPELINED` operands. |
| Two to eight lanes per element in the split-K sum | As fast as one lane. |
| TF32 by adding half a place to the bits (`+ 0x1000`) and letting `mma` truncate | Free, but the GPU's NaN (all mantissa bits set) carries into the sign and reads as 0. A guard with integer min/max cost 3 to 8%, and a guard with a compare and select much more. |
| Rounding to TF32 once in shared memory, per tile, instead of per fragment | Slower: another pass over the tile and a barrier. |
| Accumulators of the tensor-core kernel as `SIMD` vectors | 3.5 times the register moves and 50 more registers than scalars copied around each `mma`. |
| 16-byte loads of k-major A fragments | More register moves than two 8-byte loads. |
| Depth 32 with 64 x 64 warp tiles | Spilled registers. |
| Tensor-core tiles for 2 blocks per multiprocessor, or 6 stages | With padded rows, 6 stages of 64 x 64 do not fit twice in shared memory. On 1024 x 1024 x 1024 the 2-block tiles with 5 stages took 302,000 cycles, and 6 stages at one block took 374,000. 128 x 128 tiles took 293,000. A swizzled layout would fit 6 stages twice. It was not tried, as cuBLAS's 6-stage kernel keeps the tensor pipe only 4 points busier. |
| TF32 for the input and weight gradients of convolutions | 1.2 to 2 times the float32 kernels' time: both operands are gathered, element by element, and the copies bound the time. The forward pass with fewer than 256 inputs per output took up to 3.3 times as long. |
| Adding the split-K partials in the same kernel: the last block of a tile (counted with an atomic) sums them in split order | Deterministic and one launch less. But one block per tile does the whole sum after the other blocks finished. The sum of 8 splits of a 256 x 128 tile took 33,000 cycles, against 8,000 for the separate kernel. |
| Block sums inside the unsplit float32 kernel: a second set of accumulators in registers, added into every 512 terms by a branch in the tile loop | Exactly cuBLAS's error, but 37% slower on 128 x 128 tiles, 13% on 64 x 64 and 8.5% on 32 x 32. On 128 x 128 tiles that is 376,000 to 518,000 cycles on 1024 x 1024 x 1024, and 21.5 to 29.4 million on 4096 x 4096. The cost is there even when the branch is never taken. 128 + 128 sums do not fit in 255 registers. With the branch in the loop, ptxas orders the loads and the barrier differently. |
| The same with the totals in local memory and the tile loop nested in a loop over blocks | 42% and 34% slower on the two squares, 33% on 64 x 64 tiles, 21% on 32 x 32. |
| The same with the totals in registers, added in the outer loop | 14% slower on 1024 x 1024 x 1024, 18% on 64 x 64 tiles, 9% on 32 x 32. The outer loop adds 19 instructions per turn that every warp runs, to a tile loop of 340. |
| K in slices on 128 x 128 tiles, ordered or as partial products | The tile is bound by its arithmetic, not by waiting for memory, so slices only add blocks. 1024 x 1024 x 1024 took 447,000 to 471,000 cycles in 2 to 8 ordered slices, against 377,000. K = 8192 took 3.43 million against 2.90, and 2048 x 2048 x 2048 took 3.14 against 2.92. Partial products cost 16 to 34%. |
| Ordered slices for products whose slices all run at the same time | The blocks of a tile finish together and all but one wait. A waiting block still runs its polling thread, which takes instruction slots from the warps that work. 64 x 64 with K = 65536 in 36 slices took 338,000 cycles, against 233,000 with partial products. A [256 x 128] product with K = 3136 in 2 slices took 101,000, against 80,000. Without the wait, which gives the slices no order, they took 222,000 and 72,000. A pause between the polls made it worse: 382,000 and 113,000 with 8 writes to local memory, 369,000 and 113,000 with 100 turns of arithmetic. |
| The direct weight-gradient kernel reading the output gradient straight from global memory | Each lane read its own channel's plane: 29% hits in L1, 25 to 35% slower than the GEMM. Staging the rows in shared memory made it 20 to 32% faster than the GEMM. |
| A cost model for the tile and split, fitted to the sweep (block waves, occupancy, chunk length, partial sums) | Its best fit still picked tiles up to 3.4 times slower than the best on some shapes. Rules by tile count and chunk length came within 6%. |
| 64 x 64 tiles with K = 65536 split 64 times | 285,000 cycles, against 228,000 for the 256-thread 64 x 64 tile split 36 times. |
| bfloat16 tiles with 6 stages, swizzled to fit two blocks per multiprocessor as cuBLAS's | 154,800 cycles on 1024 x 1024 x 1024 against 147,100 with 4 stages, and slower on the other shapes of the sweep. |
| Separate copy code for whole bfloat16 tiles (no bounds checks) and the last partial tile | 0.8 million fewer instructions on 1024 x 1024 x 1024, but 115 registers instead of 96 and 1% more cycles. |
| bfloat16 products on unaligned rows in the register-staged SIMT kernel, with K split as for float32 | One or two blocks for the 10-output layers of the MNIST models: 2 to 7 times cuBLAS's time. Widening to float32 TF32 brings the forward passes to half of cuBLAS's time. |
| `tanh` as -m / (m + 2) with the library's `expm1` | 2.5 ulp in both types, but 5 times slower in float32 on the CPU (2.2 against 0.40 µs for 4,096 elements). On the GPU it takes 1,549 µs for 4 million float64, where the library's `expm1` alone takes 1,436. Ember's own `expm1` takes 758. |
| Float64 `tanh` from `exp(-2 \|x\|)`, with a quotient of polynomials below 0.5 | The library's float64 `exp` is up to 43,000 ulp off, the result 3,900. With an exact `exp` of Ember's own it was 2.7 ulp but slower than the `expm1` form (970 against 762 µs for 4 million on the GPU). |
| Float32 `tanh` returning 1 through a select on \|x\| ≥ 7.905, or x held at 9 and the result at 1 | 5% and 11% slower on the CPU for 65,536 elements. Holding x where the quotient first rounds to 1 costs nothing. A separate branch for tiny x cost 5%. One shared leading coefficient gives the same result. |
| bfloat16 `tanh` on the GPU with the float32 formula | 14.4 µs for 4 million elements against 12.0 with the library's float32 `tanh`, with the same 0.5 ulp. |
| `sigmoid` as t / (1 + t) or 1 / (1 + t) with t = exp(-\|x\|), scaled in two steps so that subnormal results are exact | 35 to 60% slower than the library's `exp` on the CPU in float32 and float64, 22 to 26% on the GPU in float64. One clamped `exp` is within 4%. |
| Ember's float32 `exp` for `sigmoid` on the CPU, and for bfloat16 on the GPU | 4% slower than the library's on the CPU (7.2 against 6.95 µs for 65,536). bfloat16 on the GPU: 16.5 against 12.2 µs for 4 million, with the same 0.5 ulp. |
