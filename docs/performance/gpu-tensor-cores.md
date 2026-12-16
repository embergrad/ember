# Tensor cores

Float32 matrix products can run on the tensor cores in TF32, and bfloat16 products run there in
bfloat16. Both kernels are in `tensor_core.mojo`. bfloat16 convolutions have their own kernels
in `conv_tensor_core.mojo`.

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
a select of the infinities.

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
cores do not wait for shared memory.

**Tiles and split K.** `choose_mma` picks among five tiles, all with 4 stages and depth 16. They
are 128 x 128 with 8 warps of 64 x 32, and 64 x 64, 64 x 32, 32 x 64 and 32 x 32 with 4 warps.
It splits K like the SIMT kernel: the chunks write partial products and `_add_partials` adds
them in a fixed order.

The selector uses 128 x 128 tiles only with K of at least 512 and a block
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

**Convolutions.** With TF32 on, the forward pass of a convolution with at least 256 inputs per
output (channels x kernel) runs on the tensor-core kernel. `Im2col`, which copies its own tiles,
takes the padding of the k-major layout as a parameter. The other passes stay on the float32
kernels. In the input and weight gradients both operands are gathered.
With few channels, K is too short for the 16-deep tiles.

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

**Tiles.** The tiles are those of the TF32 kernel, but the depth of a stage is 32 instead of 16:
a stage holds the same bytes. `choose_mma` skips the 128 x 128 tile in BF16.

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

### 5 x 5 forward pass

With stride 1 and padding from 0 to 2, each block computes 32 output
channels at 64 positions. The block processes 16 pairs of input channel
and kernel row at a time. Five columns per pair give 80 products per
output in five tensor-core steps. The input gather reuses the same
overlapping windows as the weight gradient below.

The shared-memory layout permutes groups of 64 elements, so each
80-element weight row occupies 128 slots. Reducing the block from 64
to 32 output channels cuts the two stages from 52 to 36 KiB.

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

### 5 x 5 weight gradients

With stride 1 and padding from 0 to 2, the five horizontal offsets for
eight neighbouring outputs cover twelve input elements. A thread loads
up to seven aligned 32-bit words, masks the borders and forms five groups
of eight bfloat16 values. Each 64 x 80 tile covers 64 output channels and
16 groups of five weights. When several blocks contribute to one tile,
Ember sums their partial results in float32 and rounds once to bfloat16.

### Stride 1 gathers

The following details and tile sizes apply to kernels three columns wide.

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

**Tiles.** All forward
tiles are 48 deep, and all weight-gradient tiles are 64 deep.

| Rows (M) | Forward and input gradient | Weight gradient |
| -------- | -------------------------- | --------------- |
| more than 32 | 64 x 64, 4 warps of 32 x 32 | 64 x 96, 4 warps of 32 x 48 |
| 17 to 32 | 32 x 64, 4 warps of 16 x 32 | 32 x 144, 6 warps of 16 x 48 |
| up to 16 | 16 x 128, 4 warps of 16 x 32 | (as above) |

Two rules change a tile. The first is for a forward pass with 17 to 32 rows and K of 288 or
less. It uses 32 x 128 tiles with warps of 32 x 32, if they give 8 blocks or more per
multiprocessor. The start and the end of a block then cost more than its tiles, and the wide
tile halves the number of blocks.

The second is for a weight gradient with more than 32 rows whose output gradient goes through
registers. It uses 8 warps of 16 x 48, which share the windows.

**Few channels.** With 1 to 4 input channels, K of the forward pass is 9 to 36.
These layers also stay in bfloat16. The forward pass normally runs on the register-staged
kernel. The input gradient runs on its [direct
kernel](gpu-conv.md#few-channels-direct-kernels), and so does the weight gradient of a 3 x 3
kernel with 1 to 3 channels. The direct kernels read 16-bit elements and add in float32.

The [RGB profile switches](gpu-tuning.md) select two exceptions for
3 × 3 filters with 3 input and 16 output channels. The forward kernel
loads one 128-pixel row per block and pads 27 coefficients to 32. The
weight gradient reuses the split-K gather with a 16 × 48 output tile
and FP32 partials. Each path can be enabled independently.
