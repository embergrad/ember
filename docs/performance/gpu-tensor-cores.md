# Tensor cores

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](results.md) for comparisons by GPU and build.

Float32 matrix products can run on the tensor cores in TF32, and bfloat16 products run there in
bfloat16. Both kernels are in `tensor_core.mojo`. bfloat16 convolutions have their own kernels
in `conv_tensor_core.mojo`. The numbers on this page are from the machine and the software that
the [overview](gpu-kernels.md) names.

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
squares with A or B transposed. The sweep timed both kernels of a split. The original picks
were 0.4% slower than the best of the sweep on average. 128 x 128 tiles need K of at least 512 and a block
for every multiprocessor. With short K, smaller tiles that give 1.5 blocks per multiprocessor
hide the latency of the few tiles each block copies. Below K = 256 nothing is split, as the
second kernel costs more than it saves. Split shapes use 64 x 64 tiles when the chunks are at
least 192 long, else 32 x 32.

A 128 x 128 block occupies one multiprocessor on the RTX 5060 Ti. At 816 x 816,
49 blocks take two waves on 36 multiprocessors. Only 13 run in the second wave.
Two smaller blocks can run together on a multiprocessor. When M, N and K are
multiples of four, Ember switches to 64 x 64 tiles if their total area is below
7/8 of the area of the large grid rounded up to whole waves. The calculation
uses the device's multiprocessor count and includes all batches. The threshold
was tuned on this card.

Two sweeps of square TF32 products compared the new rule to the previous
one, reversing the order of the builds and sizes in the second sweep.
Each size had 10 timed rows per build, alternating with PyTorch. The table
shows the reduction in mean Ember time per product. The clock check
reported no low-clock rows.

| Side | First sweep | Reverse sweep |
| ---: | ---: | ---: |
| 816 | 32.9% | 32.6% |
| 896 | 22.6% | 23.1% |
| 900 | 4.9% | 4.7% |
| 1024 (same tile) | 0.1% | 0.2% |
| 1124 | 11.4% | 11.7% |
| 1152 | 21.6% | 21.8% |
| 1344 | 16.9% | 17.0% |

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

The table predates a change to the 64 x 3136 to 128 forward pass. Its eight
32 x 32 tiles now split K eight ways to occupy 64 blocks. In two follow-up
runs on the RTX 5060 Ti, the cold cost fell from 32.8–33.4 to 30.1–31.7
thousand cycles, including the reduction. With 256 rows the same split took
over 75 thousand cycles, so the larger product keeps its original tile.

The 256 x 3136 to 128 forward pass took more than 5% longer than cuBLAS
cold and warm. The shape 256 x 784 to 128 did too, warm only, by 6%. cuBLAS runs the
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

**Other shapes.** A layer with ten outputs gives a gradient with 20 bytes per row.
In both matrix products of the backward pass this gradient is the left operand.
When its rows start on four-byte boundaries and B and C keep their 16-byte
alignment, the kernel copies A in pairs of bfloat16 elements. Four `cp.async`
instructions fill the same 16-byte group in shared memory. The last group
gets zeros for pairs beyond the row, including when A is transposed.

For other unaligned inputs, Ember casts both operands to float32 and runs
the product in TF32. TF32 holds every
bfloat16 value, so the result is the same as on the bfloat16 tensor cores. The float32 kernels
need rows of only 4 bytes, but are the kernel the TF32 setting selects. If only the rows of C
are not aligned, the product stays on the tensor cores, and the kernel writes C element by
element.

Before, these shapes ran on the register-staged SIMT kernel, 2 to 7 times slower than cuBLAS.
The casts cost about 5,000 cycles each, which is most of the time of the small products that
need them.

A convolution with a kernel 3 columns wide and stride 1 stays in bfloat16, forward and backward
([Convolutions in bfloat16](#convolutions-in-bfloat16)). The input gradient of a
1 x 1 convolution or a 3 x 3 convolution with stride 2 can use a batched product.
For 5 x 5 kernels with stride 1 and padding from 0 to 2, the
[forward pass](#5-x-5-forward-pass), [input gradient](#5-x-5-input-gradients)
and [weight gradient](#5-x-5-weight-gradients) also stay in bfloat16.
The [RTX 5060 Ti and A100-SXM4-80GB profiles](gpu-tuning.md) keep the forward and weight
gradient passes of the pointwise and stride 2 cases below in bfloat16.
Ember widens the remaining passes as
it widens these products. Their forward pass with at least 256 inputs per output runs on the
TF32 tensor cores, and their gradients run on the float32 kernels. The bias gradient sums the
16-bit output gradient directly.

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

The table above records the original sweep before paired loads. Four of
the six gaps over 5% came from the widened gradients of the 10-output layers.
In a second comparison on the same GPU, each of these products took a single
kernel with paired loads. Numbers are thousands of cycles per product, summed
over kernels and averaged over three products per run. Each range covers two
runs with the order of the builds reversed.

| Gradient | Batch | Cold, widened | Cold, pairs | Warm, widened | Warm, pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weight | 64 | 21.7–22.1 | 7.3–7.5 | 20.9–24.3 | 7.2–7.6 |
| Input | 64 | 20.6–23.5 | 7.0 | 25.0–28.6 | 6.7–7.0 |
| Weight | 256 | 28.0–30.8 | 10.0 | 23.0–24.3 | 8.8–9.5 |
| Input | 256 | 21.0–23.9 | 6.8–7.0 | 20.0–21.1 | 5.9–6.6 |

For an eager 784–128–10 MLP with SGD the kernel count per step fell from
34 to 28 at batch 64 and from 35 to 28 at batch 256. At batch 256 the sum
of cold kernel cycles fell from 239–247 thousand to 193–211 thousand.
These counts exclude host overhead.

The other two gaps in the original sweep were the forward passes of
256 x 3136 to 128, warm only, and of 256 x 4096 to 4096.
For the second, the best tile of the sweep, 32 x 64, was 1.5% faster than the 64 x 64 one
chosen. The first was 16% slower cold and warm on 32 x 64 tiles with K in 2 chunks. It now runs
on 64 x 32 tiles with 4, the fastest of the sweep cold and within 2% of it warm. The warm times
of 64 x 65536 times 65536 x 64 varied from 65,000 to 105,000 cycles between runs, and cuBLAS's
from 98,000 to 128,000. On 1024 x 1024 x 1024 Ember issues 3.6 million instructions against
cuBLAS's 3.2 million, with the same number of `ldmatrix` and `mma`.

## Convolutions in bfloat16

A bfloat16 convolution with a kernel 3 columns wide and stride 1 runs on the tensor cores in
bfloat16. This applies to the forward pass, the input gradient and the weight gradient. The
kernels are in `conv_tensor_core.mojo`. They use the instruction, the swizzled tiles and the
`ldmatrix` reads of the product kernel. The kernel can have each height, and the padding is 0
to 2.

For a 1 x 1 kernel with stride 1 and no padding, each image already has the
layout of a matrix of channels by positions. With more than four input channels
and up to 65,535 images, Ember computes the input gradient as a batched product
of the transposed weight and the output gradient. The weight is shared across
images. The usual product alignment rules decide whether to widen the operands.
For 64 images of 16 x 16 positions, 32 input and 64 output channels, this cut
the cold cost from 88.9 to 21.9 thousand cycles on the RTX 5060 Ti.

### Pointwise and stride 2 forward and weight gradients

The [device profile](gpu-tuning.md) controls four additional paths independently.
An unpadded 1 x 1 convolution at stride 1 reads a single value at each position.
A 3 x 3 convolution at stride 2 with padding 0 or 1 reads windows two pixels
apart. Both reuse the tiled tensor core kernels with float32 accumulation.
The input gradient still uses its own shape and memory checks.

### Stride 2 input gradients

For a 3 x 3 convolution with stride 2, each output position contributes to
nine pixels per input channel. Ember multiplies the transposed weight by the
output gradient of each image on tensor cores, keeping the patch gradients
in float32. Each input pixel sums up to four overlapping contributions
before rounding once to bfloat16. No two threads write the same pixel.

With padding 1 and even image dimensions, one thread writes a 2 x 2 square
starting at the center of a window. Its right and lower neighbors supply
the other contributions. The general kernel uses the parity of the padded
coordinates to find the contributing windows for one pixel at a time.

This path needs padding 0 or 1, at least 8 input and 16 output channels,
and at most 65,535 images and input channels each. Ember falls back to the
previous implementation if the float32 patches and both possible aligned
copies of the operands would exceed 64 MiB. For 64 images of 14 x 14 with
32 input and 64 output channels, the patches use 3.45 MiB and the padded
output gradient uses another 0.44 MiB.

Thousands of GPU cycles per input gradient on the RTX 5060 Ti, with cold
caches and padding 1, including packing and the overlap sum.

| Images | Side | Channels in / out | v0.3.3 | Batched product and fold |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 14 | 32 / 64 | 354.8 | 70.2 |
| 64 | 16 | 32 / 64 | 408.0 | 64.4 |
| 16 | 28 | 64 / 128 | 1073.3 | 145.0 |

For the 14 x 14 case, elapsed time per call fell from 141.7 to 37.7 µs,
including allocation and kernel launches. Each timed block made 200 calls
and synchronized the GPU at the end. These are medians over 16 blocks per
build, running the builds in both orders. The forward pass and weight
gradient use the same kernels as in v0.3.3.

### 5 x 5 forward pass

With stride 1 and padding from 0 to 2, each block computes 32 output
channels at 64 positions. The block processes 16 pairs of input channel
and kernel row at a time. Five columns per pair give 80 products per
output in five tensor-core steps. The input gather reuses the same
overlapping windows as the weight gradient below.

The shared-memory layout permutes groups of 64 elements, so each
80-element weight row occupies 128 slots. Reducing the block from 64
to 32 output channels cuts the two stages from 52 to 36 KiB. On an
RTX 5060 Ti this reduced the cold cost for 64 images of 32 x 14 x 14
with 64 output channels from 159 to 125 thousand cycles.

These are forward times in microseconds on the same GPU with padding 2.
Each entry is the median of 16 batches of 100 calls after warmup, divided
by 100. The two builds ran in both orders. The calls include output
allocation and weight packing when needed.

| Input (NCHW) | Output channels | Bias | v0.3.5 | Tensor cores |
| --- | ---: | --- | ---: | ---: |
| 64 x 32 x 14 x 14 | 64 | no | 108.0 | 45.5 |
| 64 x 32 x 14 x 14 | 64 | yes | 110.6 | 45.6 |
| 64 x 32 x 16 x 16 | 64 | no | 140.3 | 58.9 |
| 16 x 64 x 28 x 28 | 128 | no | 350.5 | 156.7 |
| 8 x 9 x 11 x 11 | 17 | no | 40.5 | 14.6 |
| 32 x 1 x 28 x 28 | 32 | no | 36.9 | 27.6 |
| 8 x 16 x 32 x 32 | 32 | no | 45.6 | 15.3 |

For comparison, these are thousands of GPU cycles per call across all
kernels, averaged over three calls without bias. Both libraries receive
NCHW tensors. PyTorch 2.15 uses cuDNN with algorithm benchmarking enabled.
The costs include any layout conversions. The selected algorithm can vary
between runs, especially for single-channel inputs.

| Input to output channels | Ember cold | cuDNN cold | Ember warm | cuDNN warm |
| --- | ---: | ---: | ---: | ---: |
| 64 x 32 x 14 x 14 to 64 | 124.8 | 225.1 | 124.3 | 146.0 |
| 16 x 64 x 28 x 28 to 128 | 423.0 | 446.5 | 422.2 | 392.0 |
| 32 x 1 x 28 x 28 to 32 | 44.5 | 161.5 | 42.0 | 70.4 |

### 5 x 5 input gradients

With more than four input channels, Ember packs the weights with input
and output channels exchanged and the 25 spatial positions in reverse
order. Each packed row ends on a multiple of eight elements. The forward
kernel then convolves the output gradient with these weights, accumulating
in float32 and writing the result in bfloat16. With one to four input
channels, the [direct kernel](gpu-conv.md#few-channels-direct-kernels)
already computes the input gradient from bfloat16 operands.

Forward padding of 0, 1 or 2 becomes 4, 3 or 2 respectively. Each word
of a window holds two bfloat16 values, so the first two words can both
contain left padding. The gather masks both words to keep values from
the previous row out of the sum. The launch counts positions using the
original image dimensions, even when the output gradient is a single pixel.

On the RTX 5060 Ti, the following input-gradient times include packing
the weights and allocating the result. The baseline is commit `1d08efd`.
Each entry is the median of 16 batches of 100 calls after warmup, divided
by 100, in microseconds. The builds ran in both orders.

| Input (NCHW) | Output channels | Padding | Baseline | Tensor cores |
| --- | ---: | ---: | ---: | ---: |
| 64 x 32 x 14 x 14 | 64 | 0 | 214.4 | 64.0 |
| 64 x 32 x 14 x 14 | 64 | 1 | 226.3 | 50.0 |
| 64 x 32 x 14 x 14 | 64 | 2 | 229.4 | 57.5 |
| 64 x 32 x 16 x 16 | 64 | 2 | 275.9 | 59.4 |
| 16 x 64 x 28 x 28 | 128 | 2 | 858.2 | 171.8 |
| 8 x 9 x 11 x 11 | 17 | 2 | 64.2 | 16.5 |
| 8 x 16 x 32 x 32 | 32 | 2 | 79.3 | 30.0 |
| 16 x 128 x 7 x 7 | 256 | 2 | 275.3 | 64.9 |

Using the same NCHW cuDNN comparison as the forward pass, these are
thousands of GPU cycles per call with padding 2. On the first shape
cuDNN selected different algorithms for the cold and warm runs.

| Input to output channels | Ember cold | cuDNN cold | Ember warm | cuDNN warm |
| --- | ---: | ---: | ---: | ---: |
| 64 x 32 x 14 x 14 to 64 | 135.1 | 383.2 | 137.6 | 129.1 |
| 16 x 64 x 28 x 28 to 128 | 436.0 | 396.5 | 441.1 | 401.7 |
| 8 x 16 x 32 x 32 to 32 | 49.7 | 97.9 | 48.5 | 106.3 |

### 5 x 5 weight gradients

With stride 1 and padding from 0 to 2, the five horizontal offsets for
eight neighbouring outputs cover twelve input elements. A thread loads
up to seven aligned 32-bit words, masks the borders and forms five groups
of eight bfloat16 values. Each 64 x 80 tile covers 64 output channels and
16 groups of five weights. When several blocks contribute to one tile,
Ember sums their partial results in float32 and rounds once to bfloat16.

On an RTX 5060 Ti, the following times in microseconds cover just the
weight gradient with padding 2. Each entry is the median of 16 timed
batches of 100 calls, divided by 100. The two builds ran in alternating
order after warmup.

| Input (NCHW) | Output channels | Write | v0.3.4 | Tensor cores |
| --- | ---: | --- | ---: | ---: |
| 64 x 32 x 14 x 14 | 64 | overwrite | 259.8 | 76.0 |
| 64 x 32 x 14 x 14 | 64 | accumulate | 246.3 | 76.1 |
| 64 x 32 x 16 x 16 | 64 | overwrite | 322.0 | 67.8 |
| 16 x 64 x 28 x 28 | 128 | overwrite | 797.3 | 262.0 |
| 8 x 9 x 11 x 11 | 17 | overwrite | 60.0 | 23.4 |

### Stride 1 gathers

The following details and tile sizes apply to kernels three columns wide.

Before, Ember widened every bfloat16 convolution. The gathers of the float32 kernels copy one
4-byte element at a time with `cp.async`, which has no 2-byte form and needs an aligned source.
A 16-bit gather can only go through registers. The register-staged kernel did that, element by
element, and was slower than the casts and the float32 kernels together (see [Dead
ends](gpu-dead-ends.md)).

**Windows.** The new kernels do not gather single elements. With stride 1, the windows of 8
neighbouring positions overlap. For one channel and one kernel row, they cover 10 neighbouring
elements of one row of the image. The three kernel columns read these elements from offsets 0, 1
and 2.

A thread loads the 6 aligned 4-byte words that hold the 10 elements (`_fetch`). It shifts three
chunks of 8 elements out of them with funnel shifts (`shf.r.clamp`), and stores each chunk with
one 16-byte store. Thus 24 elements of a tile cost 6 loads and 3 stores. The thread aligns the
words to the address, not to the row, so rows of each length and offset work.

A mask sets the elements outside the row to 0. These elements are the padding or belong to the
next row. A thread does not read a word that holds no byte of the tensor.

**Positions.** The kernels count the positions of a row up to a multiple of 8. Then 8
neighbouring columns of the product always lie in one row of one image. The forward kernel
computes the columns past the row and does not store them. A row of 14 positions (the second
layer of the MNIST model) counts as 16.

**Forward pass.** A tile is 48 deep: 16 pairs of (channel, kernel row) times the 3 kernel
columns, which is 3 steps of `m16n8k16`. A thread copies the weight in 16-byte chunks with
`cp.async`. Some weights have rows that are not a multiple of 8 long, or not aligned. For
them a small kernel first writes a copy with padded rows (`_pack_kernel`).

**Input gradient.** The input gradient of a stride-1 convolution is a forward pass. Its input
is the output gradient, its weight is the transposed weight with the kernel reversed, and its
padding is `kernel - 1 - padding`. `_pack_kernel` writes that weight, and the forward kernel
does the rest.

**Weight gradient.** K is the positions of the batch, so both tiles have rows along K. For the
output gradient, 8 positions of one channel are 16 neighbouring bytes. If a row has a multiple
of 8 positions, one `cp.async` copies them. If not, the thread loads them as a window and masks
the positions past the row.

The windows of the input fill the other tile. The three chunks of a window go to the three rows
of the kernel columns. K is split so that two blocks run on each multiprocessor. The chunks
write partial sums in float32, and `_add_partials` adds them in a fixed order.

**Two stages.** The tiles have two stages, not a ring of four. A thread holds the words of the
next tile in registers while the tensor cores multiply the current one. It stores them to the
other stage before the last step of the current tile, and one barrier follows. The loads of a
tile start one tile before its stores.

**What the first version lost.** The first version took 463,000 cycles for the forward pass of
the third SD19 layer, with the tensor pipe busy 61% of the time. cuDNN's kernel for that pass
takes 347,000 at 81%, with the same number of `mma` and `ldmatrix` instructions. Three changes
brought the time to 321,000 cycles at 87%:

- 61% of the instructions ran once per block, not once per tile. The block found its tile with
  64-bit divisions, and the store of each pair of results divided again to find its image and
  row. A two-dimensional grid gives the tile directly. One division now serves the 8 columns of
  an n8 tile. That saved 16%.
- The compiler put the shifts that use the loaded words directly after the loads. Each warp then
  waited for global memory before its `mma` instructions: 22% of the stall samples were on the
  first shift. A branch around the stores keeps them after the `mma` instructions. That saved 9%.
- Each thread divided to find the channel and the kernel row of each tile. Now it steps them
  from tile to tile. The loads of a tile also start a full tile earlier. That saved another 9%.

The same changes, and masks made of two shifts per word, brought the weight gradient of that
layer from 427,000 to 364,000 cycles. Tiles 64 deep instead of 32 brought it to 337,000: a
block has half the barriers, and the loads have twice the time.

**Tiles.** A sweep over the layers below and five more shapes chose the tiles. All forward
tiles are 48 deep, and all weight-gradient tiles are 64 deep.

| Rows (M) | Forward and input gradient | Weight gradient |
| -------- | -------------------------- | --------------- |
| more than 32 | 64 x 64, 4 warps of 32 x 32 | 64 x 96, 4 warps of 32 x 48 |
| 17 to 32 | 32 x 64, 4 warps of 16 x 32 | 32 x 144, 6 warps of 16 x 48 |
| up to 16 | 16 x 128, 4 warps of 16 x 32 | (as above) |

Two rules change a tile. The first is for a forward pass with 17 to 32 rows and K of 288 or
less. It uses 32 x 128 tiles with warps of 32 x 32, if they give 8 blocks or more per
multiprocessor. The start and the end of a block then cost more than its tiles, and the wide
tile halves the blocks. It took 5 to 14% less time on three such shapes.

The second is for a weight gradient with more than 32 rows whose output gradient goes through
registers. It uses 8 warps of 16 x 48, which share the windows. That took 2 to 8% less time on
the second MNIST layer.

Other tiles were slower. 64 x 128 forward tiles with 8 warps took 31 to 49% longer than 64 x 64.
For the weight gradient, the split that gives two blocks per multiprocessor was the fastest or
within 1% of it on all 9 shapes. One block per multiprocessor took 20 to 90% longer.

**Few channels.** With 1 to 4 input channels, K of the forward pass is 9 to 36 and too short for
tiles 48 deep. These layers also stay in bfloat16. The forward pass runs on the register-staged
kernel. The input gradient runs on its [direct
kernel](gpu-conv.md#few-channels-direct-kernels), and so does the weight gradient of a 3 x 3
kernel with 1 to 3 channels. The direct kernels read 16-bit elements and add in float32.

**Speed.** Thousands of cycles for one pass in bfloat16, PyTorch (cuDNN with `torch.autocast`)
in brackets. Negative is faster. All convolutions are 3 x 3 with padding 1.

| Convolution | Pass | Cold | Warm |
| ----------- | ---- | ---: | ---: |
| MNIST 1: 64 x 1 x 28 x 28 to 32 channels | forward | 48.5 (103), -53% | 46.2 (106), -57% |
|  | input gradient | 50.6 (149), -66% | 49.4 (128), -61% |
|  | weight gradient | 97.9 (218), -55% | 75.4 (209), -64% |
| MNIST 2: 64 x 32 x 14 x 14 to 64 | forward | 49.2 (117), -58% | 48.1 (109), -56% |
|  | input gradient | 55.8 (87.6), -36% | 53.6 (70.0), -23% |
|  | weight gradient | 70.3 (118), -40% | 59.4 (122), -51% |
| SD19 1: 128 x 1 x 128 x 128 to 16 | forward | 1527 (2119), -28% | 1526 (2140), -29% |
|  | input gradient | 729 (4613), -84% | 735 (4699), -84% |
|  | weight gradient | 2225 (3349), -34% | 2247 (3389), -34% |
| SD19 2: 128 x 16 x 64 x 64 to 32 | forward | 460 (1460), -69% | 462 (1562), -70% |
|  | input gradient | 563 (1556), -64% | 591 (1356), -56% |
|  | weight gradient | 400 (1391), -71% | 394 (1445), -73% |
| SD19 3: 128 x 32 x 32 x 32 to 64 | forward | 321 (798), -60% | 323 (842), -62% |
|  | input gradient | 340 (562), -40% | 335 (572), -41% |
|  | weight gradient | 336 (649), -48% | 327 (719), -55% |
| MNIST 1: 256 x 1 x 28 x 28 to 32 | forward | 167 (367), -54% | 168 (323), -48% |
|  | input gradient | 170 (502), -66% | 164 (488), -66% |
|  | weight gradient | 326 (527), -38% | 232 (543), -57% |
| MNIST 2: 256 x 32 x 14 x 14 to 64 | forward | 147 (332), -56% | 146 (287), -49% |
|  | input gradient | 160 (245), -35% | 155 (200), -22% |
|  | weight gradient | 172 (327), -47% | 156 (284), -45% |

cuDNN's times include its layout conversions and, in the forward pass, its separate bias kernel.
Its kernels read channels-last tensors, and PyTorch's tensors are channels-first by default.
With channels-last tensors (`torch.channels_last`) cuDNN converts nothing. The table compares
Ember, which reads channels-first tensors, with that. It covers the four layers above that have
16 or 32 input channels:

| Pass | Cold | Warm |
| ---- | ---- | ---- |
| forward | 27 to 45% faster | 26 to 49% faster |
| input gradient | 11% faster to 27% slower | 10% faster to 20% slower |
| weight gradient | 42% faster to 3% slower | 36% faster to 47% slower |

The input gradient of the second MNIST layer is 16% (batch 256) and 27% (batch 64) slower cold.
That of the third SD19 layer is 1 to 5% slower. In these passes M is 32, so each gathered
element serves half as many rows as in the forward pass. The weight gradient of the second MNIST
layer at batch 64 is 47% slower warm. There cuDNN took 44,000 cycles in one run and 69,100 in
the other, against Ember's 64,700.
