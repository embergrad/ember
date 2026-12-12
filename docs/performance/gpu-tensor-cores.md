# Tensor cores

Float32 matrix products can run on the tensor cores in TF32, and bfloat16 products run there in
bfloat16. Both kernels are in `tensor_core.mojo`. The numbers on this page are from the machine
and the software that the [overview](gpu-kernels.md) names.

## Tensor cores (TF32)

`set_float32_matmul_precision("high")` moves two kinds of work to the tensor cores
(`tensor_core.mojo`), as the same setting does in PyTorch. They are float32 products of
`Strided` operands, and the forward pass of convolutions with at least 256 inputs per output.
The kernel keeps the [pipeline](gpu-matmul.md#the-pipeline) of the float32 kernel and replaces the inner
product. Each warp multiplies a part
of the block's tile with `mma.sync.m16n8k8` instructions in TF32 (`mma` from
`max.gpu.compute.mma`, compiled to `HMMA.1688.F32.TF32`). A lane holds 4 elements of A, 2 of B
and 4 of C per instruction, at positions the instruction fixes. The instruction sums the
products in float32.

**Rounding.** The instruction reads only the top 19 bits of each input, so it truncates. Like
cuBLAS, Ember first rounds every fragment element to nearest. Truncation makes every product a
little smaller in magnitude, and sums of thousands of them drift. On 300 x 200 x 1000 the
largest relative error fell from 7e-4 to 5e-5.

From sm_90 on, `cvt.rn.tf32.f32` (ties to even) is one instruction, `F2FP.TF32`, the one
cuBLAS's kernels use. Before sm_90, PTX has only `cvt.rna` (ties away from zero). The first
version used `cvt.rna` everywhere. On sm_120 `ptxas` expands it to a compare, an add, a mask and
a select of the infinities. A 64 x 64 tile then issued 14.0 million instructions on 1024 x 1024
x 1024, against cuBLAS's 8.1 million. It took 348,000 cycles instead of 293,000.

A second method also rounds with one integer add: add half a TF32 place to the bits and let the
instruction truncate. But the GPU's own NaN (all mantissa bits set) then carries into the sign
bit and reads as 0, so a NaN would vanish from the result.

**Shared memory.** A K-contiguous operand (A of `x @ W`, both operands of `x @ W.T`) is stored
row-major in shared memory, with rows `bk + 4` long. The kernel copies it 16 bytes (4 k) at a
time and reads it with `ldmatrix`. One instruction gives a lane its whole A fragment, or the B
fragments of two n8 tiles, already in the registers the instruction takes. With rows 4 elements
longer than a multiple of 8, the 8 rows that one `ldmatrix` matrix reads lie 4 banks apart and
cover all 32.

The other operands stay k-major as in the SIMT kernel, with rows padded by 8 instead of 4. Lanes
t = 0..3 read k rows t, which then lie 8 banks apart. In A, rows g and g + 8 of each m16 tile
are stored next to each other, so a lane loads both with one 8-byte load. The kernel writes the
results to the matching rows. The partial tile at the end of K takes the next stage of the ring
like a whole one. The shared memory is dynamic: 4 stages of the 128 x 128 tile need 70 to 82 KB,
over the 48 KB a block can allocate statically.

**Fragments.** The kernel loads the fragments of the next k step while the instructions of the
current one run. At the last k step of a tile the block waits for the next tile. Thus the tensor
cores do not wait for shared memory. On 4096 x 4096 they are busy 97% of the time.

**Tiles and split K.** `choose_mma` picks among five tiles, all with 4 stages and depth 16. They
are 128 x 128 with 8 warps of 64 x 32, and 64 x 64, 64 x 32, 32 x 64 and 32 x 32 with 4 warps.
It splits K like the SIMT kernel: the chunks write partial products and `_add_partials` adds
them in a fixed order.

Its rules come from a sweep of 6 tiles and 1 to 64 splits over the 24 shapes below and the 4096
squares with A or B transposed. The sweep timed both kernels of a split. The picks are 0.4%
slower than the best of the sweep on average. 128 x 128 tiles need K of at least 512 and a block
for every multiprocessor. With short K, smaller tiles that give 1.5 blocks per multiprocessor
hide the latency of the few tiles each block copies. Below K = 256 nothing is split, as the
second kernel costs more than it saves. Split shapes use 64 x 64 tiles when the chunks are at
least 192 long, else 32 x 32.

**Speed.** Thousands of cycles for one product with TF32 on, PyTorch (cuBLAS with
`torch.set_float32_matmul_precision("high")`) in brackets. Negative is faster. Split products
include the kernel that adds the partials.

| Product | Cold | Warm |
| ------- | ---: | ---: |
| 1024 x 1024 x 1024 | 292 (279), +4.8% | 291 (278), +4.6% |
| 4096 x 4096 x 4096 | 15864 (15624), +1.5% | 15866 (15622), +1.6% |
| 4096 x 4096 x 4096, A transposed | 15842 (15572), +1.7% | 15843 (15570), +1.8% |
| 4096 x 4096 x 4096, B transposed | 15653 (15557), +0.6% | 15650 (15557), +0.6% |
| `Linear` forward, 64 x 784 to 128 | 20.3 (21.6), -6.0% | 16.7 (22.2), -25% |
| its weight gradient | 10.7 (10.9), -1.8% | 9.8 (9.9), -1.0% |
| its input gradient | 11.9 (12.1), -1.7% | 10.3 (11.2), -8.0% |
| `Linear` forward, 256 x 784 to 128 | 28.4 (27.6), +2.9% | 24.6 (23.2), +6.0% |
| its weight gradient | 17.7 (18.1), -2.2% | 16.5 (17.0), -2.9% |
| its input gradient | 16.9 (18.7), -9.6% | 15.8 (17.5), -9.7% |
| `Linear` forward, 256 x 128 to 10 | 10.6 (16.5), -36% | 9.0 (15.5), -42% |
| its weight gradient | 15.7 (15.4), +1.9% | 13.7 (14.6), -6.2% |
| its input gradient | 8.2 (16.9), -52% | 7.0 (14.3), -51% |
| `Linear` forward, 64 x 128 to 10 | 10.5 (15.7), -33% | 9.1 (14.9), -39% |
| its weight gradient | 9.5 (15.1), -37% | 7.9 (13.8), -43% |
| its input gradient | 8.3 (15.9), -48% | 7.0 (13.9), -50% |
| `Linear` forward, 64 x 3136 to 128 | 35.3 (32.5), +8.6% | 29.5 (27.8), +6.1% |
| its weight gradient | 20.2 (21.7), -6.9% | 18.1 (19.9), -9.0% |
| its input gradient | 19.0 (21.3), -11% | 16.0 (18.2), -12% |
| `Linear` forward, 256 x 3136 to 128 | 56.4 (49.2), +15% | 48.3 (42.7), +13% |
| its weight gradient | 39.4 (47.0), -16% | 36.6 (45.1), -19% |
| its input gradient | 42.7 (50.6), -16% | 41.7 (49.5), -16% |
| `Linear` forward, 256 x 4096 to 4096 | 1090 (1057), +3.2% | 1090 (1056), +3.2% |
| its weight gradient | 1116 (1153), -3.2% | 1117 (1151), -2.9% |
| 16 x 144 times 144 x 50176 | 185 (209), -12% | 102 (178), -43% |
| 64 x 65536 times 65536 x 64 | 229 (229), +0.0% | 158 (165), -3.8% |

Two shapes take more than 5% longer than cuBLAS, cold and warm. They are the forward passes of
256 and 64 x 3136 to 128. The shape 256 x 784 to 128 does too, warm only, by 6%. cuBLAS runs the
same algorithm there (64 x 64 tiles, K split in 4, a separate kernel for the partials), but with
6 stages instead of 4. Its main kernel takes 41,000 cycles on the 256-row one against Ember's
46,000.

Ember's 64 x 64 tile with 6 stages fits once per multiprocessor. It was 4% faster on that shape
and within the noise of the others. Ember does not use it. On 1024 x 1024 x 1024, 64 blocks of
128 x 128 on 36 multiprocessors leave the tensor pipe busy 81% of the time against cuBLAS's 85%.

**Convolutions.** With TF32 on, the forward pass of a convolution with at least 256 inputs per
output (channels x kernel) runs on the tensor-core kernel. `Im2col`, which copies its own tiles,
takes the padding of the k-major layout as a parameter. The other passes stay on the float32
kernels, which are faster for them. In the input and weight gradients both operands are
gathered, and the copies bound the time. The tensor-core kernel took 1.2 to 2 times as long.
With few channels, K is too short for the 16-deep tiles.

Thousands of cycles, PyTorch (cuDNN with `torch.backends.cudnn.allow_tf32`) in brackets:

| Convolution (3 x 3, padding 1) | Pass | Cold | Warm |
| ------------------------------ | ---- | ---: | ---: |
| MNIST 1: 64 x 1 x 28 x 28 to 32 channels | forward | 49.5 (196.0), -75% | 48.8 (101.2), -52% |
|  | input gradient | 64.3 (128.4), -50% | 56.8 (119.6), -52% |
|  | weight gradient | 80.1 (133.9), -40% | 60.3 (64.3), -6.2% |
| MNIST 2: 64 x 32 x 14 x 14 to 64 | forward (TF32) | 124 (164), -24% | 118 (142), -17% |
|  | input gradient | 203 (279), -27% | 199 (166), +19% |
|  | weight gradient | 188 (177), +6.7% | 171 (174), -2.1% |
| SD19 1: 128 x 1 x 128 x 128 to 16 | forward | 1352 (3100), -56% | 1352 (3164), -57% |
|  | input gradient | 924 (1640), -44% | 891 (1652), -46% |
|  | weight gradient | 1478 (2760), -46% | 1470 (2836), -48% |
| SD19 2: 128 x 16 x 64 x 64 to 32 | forward | 1584 (2385), -34% | 1588 (2626), -40% |
|  | input gradient | 2723 (3278), -17% | 2718 (3289), -17% |
|  | weight gradient | 2194 (2226), -1.4% | 2201 (2313), -4.8% |
| SD19 3: 128 x 32 x 32 x 32 to 64 | forward (TF32) | 1084 (1478), -27% | 1082 (1694), -36% |
|  | input gradient | 1661 (1706), -2.6% | 1662 (1628), +2.1% |
|  | weight gradient | 1517 (1389), +9.2% | 1496 (1487), +0.6% |

The two TF32 forward passes take 13 to 14% less time than in float32. cuDNN's times include
its layout conversions and, in the forward pass, its separate bias kernel.

## Tensor cores (bfloat16)

`bfloat16` products run on the tensor cores whenever both operands' rows start on 16-byte
boundaries (lengths a multiple of 8), with no setting. The kernel is `_gemm_mma16_kernel` in
`tensor_core.mojo`. It uses `mma.sync.m16n8k16` with bfloat16 inputs and float32 sums
(`HMMA.16816.F32.BF16`).

A lane holds 8 elements of A, 4 of B and 4 of C per instruction. Every fragment, of either
operand in either layout, comes from one `ldmatrix`. The kernel reads a k-major tile with
`ldmatrix.trans`, which hands each lane the same registers a k-contiguous tile would. Rows of C
stay in order.

The kernel rounds the float32 sums to bfloat16 once, also when it adds the product to C.
`Output.store` takes the sums in float32, adds C to them, and rounds the result. To round the
product first and add in bfloat16 changed 10% of the elements in one test. The test added a 64 x
64 x 64 product to a C of 10 times its size.

**Shared memory.** The tiles are stored without padding and swizzled. An XOR with the low bits
of the row permutes the 16-byte chunks of a row (`_swz`). Thus the 8 rows one `ldmatrix` matrix
reads fall in all 32 banks. Unpadded, 4 stages of 64 x 64 tiles at depth 32 take 32 KB. Each
lane computes its `ldmatrix` addresses once, for all stages.

The first version had rows padded by 16 bytes and computed the addresses per fragment. It took
157,500 cycles on 1024 x 1024 x 1024 with the tensor pipe busy 85% of the time. This one takes
146,600 at 92.5%, and cuBLAS 144,000 at 94.9%.

**Tiles.** The tiles are those of the TF32 kernel, but the depth of a stage is 32 instead of 16:
a stage holds the same bytes. A sweep had 7 tiles and 1 to 32 splits over the 20 shapes whose
sizes are multiples of 8. 128 x 128 tiles were never the fastest in it, so `choose_mma` skips
them. It keeps the TF32 rule for tiles that fill the GPU without a split.

The products that no tile fills have their own rules. A bfloat16 product takes half the time of
the TF32 one. Thus the kernel that adds the partial sums of a split, 5,000 cycles and more,
weighs twice as much.

The first rules were the TF32 ones with half the blocks per multiprocessor. A sweep of 4 tiles
and 1 to 32 splits ran over 49 such shapes, cold and warm. The shapes have K from 320 to 65536
and 1 to 91 blocks of 32 x 32. It showed their picks 13% (cold) and 19% (warm) slower than the
best on average.

They split too early (128 x 128 x 512 in two: 16,300 cycles against 11,600 unsplit). One of
them, 64 x 64 tiles with a split, could never apply. It asked for at least 1 block per
multiprocessor after it capped the split at 0.9. The rules from that sweep:

- 32 x 32 tiles without a split while K is below 768 plus 48 per block of 32 x 32 (at most 64
  blocks count). A split pays by using idle multiprocessors, so the fewer a product leaves idle,
  the longer K must be. 32 x 512 x 1280 (16 blocks) is 6% faster unsplit, and 128 x 64 x 1280 (8
  blocks) is 11% faster in 4 chunks.
- Above that, from 16 blocks of 32 x 32 on, 64 x 32 tiles if they cover at most 4/3 of the rows.
  They are split for about 2.2 blocks per multiprocessor (80 on this card). 192 x 192 x 4096
  takes 38,200 cycles in 4 chunks, and 48,700 on 32 x 32 tiles unsplit.
- Otherwise 32 x 32 tiles, split for about 1.8 blocks per multiprocessor (64).

The number of chunks is the power of 2 nearest to the target, at most 32, with chunks of at
least 256. On average the picks are 1.1% (cold) and 1.6% (warm) slower than the best of the
sweep. They are 10% and 11% faster than those of the first rules. These averages do not include
64 x 64 x 65536 warm. There 16 chunks took twice as long as 32 on the three smaller tiles
(119,200 cycles against 60,000 on 32 x 32). 64 x 64 tiles with 4 chunks were the fastest for two
of the 49 shapes (160 x 160 x 5000 by 9%). No rule covers them.

**Other shapes.** Ember widens a product whose operand rows do not start on 16-byte boundaries.
It casts both operands to float32, and the float32 product runs in TF32. TF32 holds every
bfloat16 value, so the result is the same as on the bfloat16 tensor cores. The float32 kernels
need rows of only 4 bytes, but are the kernel the TF32 setting selects. If only the rows of C
are not aligned, the product stays on the tensor cores, and the kernel writes C element by
element.

Before, these shapes ran on the register-staged SIMT kernel, 2 to 7 times slower than cuBLAS.
The casts cost about 5,000 cycles each, which is most of the time of the small products that
need them.

Ember widens convolutions the same way, forward and backward. The gathers of the float32 kernels
copy 4 bytes at a time with `cp.async`, which has no 2-byte form. Thus a 16-bit gather could
only be staged in registers. The forward pass with at least 256 inputs per output runs on the
TF32 tensor cores. The gradients run on the float32 kernels. The bias gradient sums the 16-bit
output gradient directly.

**Speed.** Thousands of cycles for one bfloat16 product, PyTorch (cuBLAS in bfloat16) in
brackets. Negative is faster.

| Product | Cold | Warm |
| ------- | ---: | ---: |
| 1024 x 1024 x 1024 | 147.6 (144.4), +2.2% | 146.9 (143.2), +2.6% |
| 4096 x 4096 x 4096 | 7722 (7628), +1.2% | 7721 (7625), +1.3% |
| 4096 x 4096 x 4096, A transposed | 7739 (7619), +1.6% | 7745 (7617), +1.7% |
| 4096 x 4096 x 4096, B transposed | 7634 (7591), +0.6% | 7633 (7588), +0.6% |
| `Linear` forward, 64 x 784 to 128 | 16.3 (16.6), -1.8% | 12.2 (15.4), -21% |
| its weight gradient | 9.4 (10.2), -7.8% | 9.1 (9.7), -6.2% |
| its input gradient | 9.5 (10.1), -5.9% | 8.8 (9.3), -5.4% |
| `Linear` forward, 256 x 784 to 128 | 17.3 (20.3), -15% | 14.7 (21.1), -30% |
| its weight gradient | 12.9 (21.5), -40% | 12.5 (20.7), -40% |
| its input gradient | 13.1 (17.4), -25% | 12.0 (16.9), -29% |
| `Linear` forward, 256 x 128 to 10 | 8.5 (16.1), -47% | 8.4 (15.9), -47% |
| its weight gradient (widened) | 31.8 (14.3), +122% | 30.8 (14.9), +107% |
| its input gradient (widened) | 24.8 (17.1), +45% | 24.5 (17.0), +44% |
| `Linear` forward, 64 x 128 to 10 | 8.3 (16.2), -49% | 8.1 (16.0), -49% |
| its weight gradient (widened) | 25.9 (8.7), +198% | 23.7 (8.7), +172% |
| its input gradient (widened) | 24.4 (18.4), +33% | 22.4 (18.6), +20% |
| `Linear` forward, 64 x 3136 to 128 | 23.6 (25.4), -7.1% | 18.1 (21.8), -17% |
| its weight gradient | 14.0 (17.4), -20% | 12.3 (16.6), -26% |
| its input gradient | 13.7 (15.9), -14% | 11.6 (14.7), -21% |
| `Linear` forward, 256 x 3136 to 128 | 33.9 (32.9), +3.0% | 30.4 (28.3), +7.4% |
| its weight gradient | 23.9 (39.4), -39% | 22.8 (38.2), -40% |
| its input gradient | 26.2 (38.3), -32% | 24.6 (37.4), -34% |
| `Linear` forward, 256 x 4096 to 4096 | 551 (507), +8.7% | 550 (508), +8.3% |
| its weight gradient | 526 (519), +1.3% | 519 (519), +0.0% |
| 16 x 144 times 144 x 50176 | 98.8 (105.3), -6.2% | 60.3 (79.9), -25% |
| 64 x 65536 times 65536 x 64 | 120.6 (122.9), -1.9% | 65.1 (97.7), -33% |

Six take more than 5% longer than cuBLAS. Four are the widened gradients of the 10-output
layers, whose three casts alone take about 15,000 cycles. A kernel that copies unaligned 16-bit
tiles through registers into the tensor cores would remove them. That kernel is not written.

The others are the forward passes of 256 x 3136 to 128, warm only, and of 256 x 4096 to 4096.
For the second, the best tile of the sweep, 32 x 64, was 1.5% faster than the 64 x 64 one
chosen. The first was 16% slower cold and warm on 32 x 64 tiles with K in 2 chunks. It now runs
on 64 x 32 tiles with 4, the fastest of the sweep cold and within 2% of it warm. The warm times
of 64 x 65536 times 65536 x 64 varied from 65,000 to 105,000 cycles between runs, and cuBLAS's
from 98,000 to 128,000. On 1024 x 1024 x 1024 Ember issues 3.6 million instructions against
cuBLAS's 3.2 million, with the same number of `ldmatrix` and `mma`.
