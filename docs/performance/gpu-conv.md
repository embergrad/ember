# Convolution on the GPU

The numbers on this page are from the machine and the software that the
[overview](gpu-kernels.md) names.

The three products of a convolution are matrix products whose operands are gathered from the
images, so no im2col matrix is written to memory:

| Product | M | N | K |
| ------- | - | - | - |
| forward | out channels | batch x out positions | in channels x kernel |
| input gradient | in channels | batch x in positions | out channels x kernel |
| weight gradient | out channels | in channels x kernel | batch x out positions |

The address of a gathered element depends on k through a division (channel, kernel row, kernel
column), so it is not `AFFINE`. The first version computed every element's address before each
copy, and that cost more than staging the tiles in registers.

The gather operands are now `PIPELINED`. At the start of a block each thread computes what it
can about the rows or columns it copies (`start`). For 4 output positions, that is the image
offset and the corner of their windows. For each tile the thread decodes its k once and derives
the addresses from that (`copy`). A thread's copies of a tile share one k in both layouts above,
so the division happens once per tile, not once per element.

The tile shapes for gathers were chosen by a sweep over the benchmark layers, not by
`_choose`'s areas (`_gather`): all have 128 threads and depth 8.

| Rows (M) | Forward and input gradient | Weight gradient |
| -------- | -------------------------- | --------------- |
| more than 32 | 64 x 64, 8 x 4 per thread, 4 stages | 64 x 128, 8 x 8, 6 stages |
| 17 to 32 | 32 x 128, 8 x 4, 2 stages | 32 x 64, 8 x 4, 3 stages |
| up to 16 | 16 x 128, 4 x 4, 4 stages | (as above) |

More threads per block mattered more than fewer reads per multiplication. 64 x 128 tiles with 8
x 8 results per thread took 30% longer on a 64-channel forward pass. 32-row tiles with 3 or 4
stages took 3 to 10% longer than with 2.

## Few channels: direct kernels

With 1 to 4 input channels the input gradient is a product with 1 to 4 rows, and the smallest
GEMM tile has 16. `_input_grad_direct_kernel` skips the GEMM. For all input channels at 4
neighbouring positions of a row, a thread sums the output gradients of the windows that contain
them. It loads the 6 output gradients that a 3 x 3 kernel row covers once and slides over them
in registers. When there are few positions, 2 to 8 neighbouring lanes split the output channels
and add their sums with warp shuffles. On MNIST's first layer 8 lanes halved the time.

The weight gradient of a 3 x 3, stride-1 convolution with 1 to 3 input channels has 9 to 27
columns. `_weight_grad_direct_kernel` gives each lane of a warp one output channel.

The warp walks along rows of the output, 32 positions at a time. It copies the output gradients
of those positions for its 32 channels into shared memory, one coalesced row per channel. It
also copies the 3 x 34 input values under them. Each lane then slides its 3 x 3 window along the
32 positions. Each block (one per multiprocessor) writes its sums, and a second kernel adds the
blocks' sums, one warp per weight, in a fixed order.

A warp's staging area is 1,056 elements of output gradient, 102 of input per channel and 288 of
sums per channel. A block has 8 warps: 11,568 elements with 1 channel, 17,808 with 3. In 4-byte
elements that is 46 to 71 KB of the 99 KB of shared memory a block may use. In float64 it is 93,
118 and 142 KB for 1, 2 and 3 channels. The assembler refuses a kernel that declares more than
the limit.

The channel count is known only when a program runs. Thus every program with a float64
convolution contained the three kernels, and none compiled, even one that only ran on the CPU.
Blocks of 8-byte elements have 4 warps (46 to 71 KB again), and `test/training_gpu_test.mojo`
runs float64 convolutions on both devices: they agree to 1e-15.

## bfloat16

A bfloat16 convolution with a kernel 3 columns wide and stride 1 runs on the tensor cores in
bfloat16. Its kernels are in `conv_tensor_core.mojo`, not in `conv.mojo`. They gather whole
windows through registers. [Convolutions in
bfloat16](gpu-tensor-cores.md#convolutions-in-bfloat16) describes them.

With 1 to 4 input channels, such a convolution also stays in bfloat16. Its forward pass uses the
register-staged kernel, and its gradients use the direct kernels above where these apply.

The input gradient can also use a batched matrix product for 1 x 1 kernels with stride 1
and for [3 x 3 kernels with stride 2](gpu-tensor-cores.md#stride-2-input-gradients).
For 5 x 5 kernels with stride 1 and padding from 0 to 2, all three passes
stay in bfloat16. The [forward pass](gpu-tensor-cores.md#5-x-5-forward-pass)
and [weight gradient](gpu-tensor-cores.md#5-x-5-weight-gradients) use tensor
cores. The [input gradient](gpu-tensor-cores.md#5-x-5-input-gradients) uses
the direct kernel for up to four input channels and tensor cores above that.
On the RTX 5060 Ti, the [GPU profile](gpu-tuning.md) also enables BF16 forward
and weight gradients for unpadded 1 x 1 kernels at stride 1 and 3 x 3 kernels at
stride 2 with padding 0 or 1. The remaining passes widen bfloat16 inputs to float32.
