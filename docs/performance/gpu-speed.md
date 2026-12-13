# GPU speed against PyTorch

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](results.md) for comparisons by GPU and build.

This page gives the method of the comparisons and the tables for single operations. The
numbers are from the machine and the software that the [overview](gpu-kernels.md) names.
[Training on the GPU](gpu-training.md) has the times of complete training steps.

## Measuring kernels

The card changes its clock with the load ([Benchmarks](benchmarks.md#the-clock-of-the-card)),
and the clock differs from run to run. A kernel's duration varied by up to 30% even under
Nsight Compute. Its cycle count (`sm__cycles_elapsed.max`) varies by about
1%. Thus the comparison of the kernels is in cycles, summed over all kernels of an operation (a
split-K product counts its add).

Nsight Compute empties the caches before each kernel by default ("cold"). Within a training step
the input of a kernel is often still in the 32 MB L2 cache, written by the kernel before.
`--cache-control none` keeps the caches ("warm"). The tables give both.

PyTorch was run with TF32 off and `cudnn.benchmark` on. cuDNN then picks its algorithm in each
process, and the pick varies. MNIST's first input gradient took 86 thousand cycles in one run
and 110 in another. The tables show one run.

## Elementwise operations, sums and pooling

The same sizes and timing loop on both sides: 10 runs to warm up, then the mean of 50 runs
between two synchronizations. The table shows the best of three rounds, in µs. The GPU switches
between two speeds from run to run, so single runs vary by up to 20%.

| Operation | Ember | PyTorch |
| --------- | ----: | ------: |
| add, 1,024 elements | 5.7 | 7.7 |
| add, 16.8 million | 532 | 544 |
| relu, 16.8 million | 366 | 370 |
| sigmoid, 16.8 million | 366 | 370 |
| tanh, 16.8 million | 367 | 370 |
| `max_pool2d`, 64 x 16 x 128 x 128 | 189 | 320 |
| `max_pool2d_backward`, same input | 410 | 758 |
| `sum`, 16.8 million | 171 | 170 |
| `sum_rows`, 131,072 x 128 | 189 | 184 |

The elementwise operations and the sums run at 360 to 390 GB/s, close to what this card's memory
delivers in practice. Thus there is little left to gain on them. PyTorch's pooling reaches 200
to 260 GB/s on these sizes, and its backward also reads the indices saved by the forward pass.

## Matrix products and convolutions

Thousands of cycles for one operation, PyTorch (cuBLAS, cuDNN) in brackets. Negative is faster.

| Product | Cold | Warm |
| ------- | ---: | ---: |
| 1024 x 1024 x 1024 | 375 (417), -10% | 374 (418), -11% |
| 4096 x 4096 x 4096 | 21092 (21172), -0.4% | 21086 (21014), +0.3% |
| `Linear` forward, 64 x 784 to 128 | 20.3 (25.1), -19% | 17.7 (21.4), -17% |
| its weight gradient | 12.2 (11.9), +2.5% | 11.5 (11.4), +0.9% |
| its input gradient | 14.0 (22.0), -36% | 13.5 (18.9), -29% |
| `Linear` forward, 256 x 784 to 128 | 34.2 (39.8), -14% | 32.5 (32.6), -0.3% |
| its weight gradient | 23.7 (24.6), -3.7% | 22.6 (23.8), -5.0% |
| its input gradient | 23.5 (28.0), -16% | 22.5 (27.4), -18% |
| `Linear` forward, 256 x 128 to 10 | 12.7 (15.2), -16% | 12.5 (14.7), -15% |
| its weight gradient | 14.6 (40.5), -64% | 12.7 (29.9), -58% |
| its input gradient | 7.9 (17.0), -54% | 7.6 (16.3), -53% |
| `Linear` forward, 64 x 128 to 10 | 12.6 (14.9), -15% | 12.4 (15.0), -17% |
| its weight gradient | 9.3 (19.2), -52% | 9.4 (19.7), -52% |
| its input gradient | 7.8 (13.7), -43% | 7.6 (14.0), -46% |
| `Linear` forward, 64 x 3136 to 128 | 36.5 (46.5), -22% | 34.2 (47.2), -28% |
| its weight gradient | 19.8 (20.0), -1.0% | 19.3 (20.3), -4.9% |
| its input gradient | 23.8 (28.3), -16% | 23.2 (28.3), -18% |
| `Linear` forward, 256 x 3136 to 128 | 76.7 (100.8), -24% | 74.4 (99.9), -26% |
| its weight gradient | 50.5 (53.0), -4.7% | 50.5 (52.9), -4.5% |
| its input gradient | 53.1 (52.7), +0.8% | 52.9 (52.5), +0.8% |
| `Linear` forward, 256 x 4096 to 4096 | 1660 (2300), -28% | 1705 (2271), -25% |
| its weight gradient | 1431 (1391), +2.8% | 1429 (1393), +2.6% |
| 16 x 144 times 144 x 50176 | 197 (190), +3.7% | 177 (191), -7.8% |
| 64 x 65536 times 65536 x 64 | 234 (238), -1.3% | 184 (244), -25% |

| Convolution (3 x 3, padding 1) | Pass | Cold | Warm |
| ------------------------------ | ---- | ---: | ---: |
| MNIST 1: 64 x 1 x 28 x 28 to 32 channels | forward | 48 (113), -57% | 48 (101), -52% |
| | input gradient | 63 (110), -43% | 58 (314), -81% |
| | weight gradient | 80 (129), -38% | 62 (83), -25% |
| MNIST 2: 64 x 32 x 14 x 14 to 64 | forward | 145 (194), -25% | 146 (187), -22% |
| | input gradient | 201 (287), -30% | 199 (205), -3% |
| | weight gradient | 186 (195), -5% | 172 (170), +1.1% |
| SD19 1: 128 x 1 x 128 x 128 to 16 | forward | 1352 (3045), -56% | 1352 (3157), -57% |
| | input gradient | 989 (1640), -40% | 912 (1660), -45% |
| | weight gradient | 1500 (2827), -47% | 1513 (2908), -48% |
| SD19 2: 128 x 16 x 64 x 64 to 32 | forward | 1581 (2533), -38% | 1642 (2649), -38% |
| | input gradient | 2725 (3290), -17% | 2721 (3303), -18% |
| | weight gradient | 2241 (2305), -3% | 2228 (2268), -2% |
| SD19 3: 128 x 32 x 32 x 32 to 64 | forward | 1245 (1994), -38% | 1245 (1943), -36% |
| | input gradient | 1663 (1667), -0.3% | 1663 (1674), -0.7% |
| | weight gradient | 1552 (1899), -18% | 1495 (1910), -22% |

PyTorch's forward times include its separate bias kernel. Ember adds the bias when it writes the
result. The largest products remain about even with cuBLAS. Both run the same SIMT algorithm at
the same tile shape. The assembler ptxas schedules small source changes differently enough to
move the 4096 product by up to 7%.
