# Matrix product on the GPU

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](results.md) for comparisons by GPU and build.

`gemm[A, B, C]` computes C = A B (or C += A B) for a batch of products. `A` and `B` are operand
types. They say where element (row, k) of each matrix is. Thus one kernel serves plain matrices,
transposed ones and the gathers of a convolution. `C` says how to write a result. For plain
matrices the operand is `Strided`: offsets from two strides, with k either contiguous
(`K_CONTIGUOUS`) or not.

The numbers on this page are from the machine and the software that the
[overview](gpu-kernels.md) names.

## The pipeline

Each block computes one tile of C. The main kernel, `_gemm_async_kernel`, keeps `stages` tiles
of A and B in shared memory (4 for the largest tiles). While the block multiplies one, the
copies of the next ones are in flight. They use `cp.async`, which copies from global to shared
memory and does not pass through registers. The order inside a tile follows CUTLASS's SIMT
kernels:

- At the first k row of tile j, the threads issue the copies of tile j + stages - 1 into the
  buffer that tile j - 1 freed.
- At the last k row they wait for tile j + 1 and synchronize once. Then they load its first
  fragments while the multiplications of the last row still run.

When K is not a multiple of the tile depth, the kernel copies the partial tile first into an
extra buffer and multiplies it after the loop. Thus the loop itself has no bounds checks along
k.

How a thread copies depends on the operand:

- **k contiguous** (A of `x @ W`, both operands of a weight gradient): one 4-byte copy per
  element. A warp takes 8 consecutive k of 4 rows, CUTLASS's "align1" map. In global memory that
  is 4 whole 32-byte sectors per copy instruction. In shared memory it is 32 different banks,
  because tiles are stored there k-major with rows padded by 4 elements.
- **Rows contiguous**: 16-byte copies of 4 neighbouring rows of one k (`RUNS`).

For `Strided` operands (`AFFINE`), moving one tile along k moves every source address by the
same amount. Each thread computes its offsets once and then adds a constant per tile: the copy
of a whole tile costs about one instruction per copy.

Each thread accumulates its results (8 x 16 for the largest tiles) in a nested `Array` of
scalars. Both alternatives cost time. One flat `Array` of 128 scalars stayed in local memory
(2368 spills, 15 times slower). One long SIMD vector made LLVM swap register halves at every
turn of the loop (30 to 64 moves per tile).

## Tile sizes and split K

| Tiles | Block | Per thread | Stages | Used for |
| ----- | ----- | ---------- | -----: | -------- |
| `LARGE` | 128 x 128 x 8 | 8 x 16 | 4 | Products with many tiles. The shape of cuBLAS's `128x128_8x4` SIMT kernel. |
| `TILE_64` | 64 x 64 x 8 | 8 x 4 | 4 | Products that 64 x 64 tiles fill, but 128 x 128 do not. |
| `ROWS_32` | 32 x 64 x 8 | 8 x 4 | 3 | At most 32 rows. |
| `SMALL` | 32 x 32 x 16 | 4 x 4 | 4 | Small products, and K split up to chunks of 1024. |
| `SPLIT_64` | 64 x 64 x 16 | 8 x 4 | 4 | Few tiles and K up to 16384, split. |
| `MEDIUM` | 64 x 64 x 32 | 4 x 4 | 3 | Few tiles and longer K, split: 256 threads. |

The kernel splits K for two reasons. When the tiles leave multiprocessors idle, the splits give
them work. When K is long, each split is a shorter sum, which loses less to rounding. A split
takes one of two forms:

- **Partial products.** Each split writes its product to a buffer and a second kernel adds
  them in a fixed order.
- **[Ordered slices](#ordered-slices).** Each slice adds its sums to C itself, one slice
  after the other, with no buffer and no second kernel.

Both give the same result at every run.

`_choose_async` picks the tile and the split by rules taken from two sweeps, measured in cycles.
The first sweep had 17 tiles times 1 to 16 splits on 24 shapes. The shapes were the squares and
long K below, and the linear layers of the MNIST models at batch 64 and 256, forward and
backward. The second sweep had 6 tiles in 1 to 16 slices on 27 shapes with K from 1024 to 16384.
The rules:

1. 128 x 128 tiles if they give each multiprocessor two blocks, or one block when K is at
   least 512. Larger tiles read A and B less often, but only pay when K is long. On a
   [256 x 3136] product with K = 128 they took 19% longer than 64 x 64. They never run in
   slices.
2. With at most 32 rows, 32 x 64 tiles if they fill the GPU. From K = 4096 they run in 2 ordered
   slices.
3. `TILE_64`, then `SMALL`, the first that gives each multiprocessor a block without
   covering more than a quarter beyond C. With a long K, 64 x 64 tiles in slices replace
   both:
    - `TILE_64` fills the GPU and K is at least 4096: ordered slices of 512 terms, at most
      16. For full tiles in a single product, K from 2048 to 4095 and divisible
      by 64 gives eight ordered slices.
    - Only `SMALL` fills it and K is at least 1024. With 16 or more tiles of 64 x 64, ordered
      slices of 256 to 512 terms that give each multiprocessor 3 blocks. If those tiles cover
      more than a quarter beyond C, this applies from K = 4096 only. With fewer tiles, partial
      products on `SPLIT_64`.
4. Otherwise, with K below 192, `SMALL` without a split. The sums of a split need a second
   kernel, about 2 µs, which costs more than it saves. With longer K, `SMALL` with K split for
   about 1.8 blocks per multiprocessor, in chunks of at least 64.
5. If those chunks would be longer than 1024, `SPLIT_64` for K up to 16384, and `MEDIUM`
   beyond, split for one block per multiprocessor.

The earlier rule took the tile that wastes the least area among those whose blocks, split, fill
the GPU. It was tuned on the squares, one linear layer and long K, and picked badly for the
other layers of a training step. For a [256 x 128] product with K = 784 it picked 128 x 128
tiles split 24 times (72,400 cycles, against 40,700 for cuBLAS). For its weight gradient it
picked 8 splits of K = 256 (73,400 against 24,600). On the 24 shapes the rules pick a tile and
split at most 6% slower than the best of the sweep. Every shape is now at most 3.7% slower than
cuBLAS with cold caches and 2.6% with warm caches.

The [sweep over 50 square sizes](benchmarks.md#matrix-product-on-the-gpu) shows a limit of the
float32 kernel, for rows that are not a multiple of 4 elements long. Ember is then 2 to 25%
slower than cuBLAS at most sizes from 1432. At smaller sizes it is up to 36% slower.

Elements that are not 4 bytes wide, and operands that cannot copy whole tiles, use the older
kernel, `_gemm_kernel`. It stages the next tile in registers (the `STAGED_*` tiles).

## Ordered slices

One sum per thread over a long K loses accuracy: every add rounds, and when the terms are
alike each add rounds the same way. Over K = 4096 equal terms the sum is off by 9 times as
much as sums of 512 terms added afterwards.

For one matrix product where the 64 × 64 tile fills the GPU and the larger
tile was ruled out, Ember also uses eight ordered slices from K = 2048 up
to 4095 when the output tiles and their K steps are full. On the RTX 5060 Ti,
the cold cost of a 512 × 512 output at K = 2048 fell from 255 to 244 thousand
cycles. For a 448 × 448 output at K = 3072 it fell from 375 to 265 thousand.
Forcing eight slices on a 513 × 511 output at K = 2049 raised the cost from
301 to 332 thousand cycles, so that case keeps one sum.

cuBLAS has no block sums in its kernel either. Its float32 kernels are CUTLASS's SIMT kernels
(`cutlass_80_simt_sgemm_128x128_8x4`, `128x64_8x5`, `64x64_8x5`, `128x32_8x5` in the profiler).
They have one sum per thread like Ember's, but with K in slices along the z axis of the grid.
The profiler shows:

- 8 slices of 64 x 64 tiles for a [128 x 784] product with K = 4096,
- 9 slices of 128 x 64 tiles for 512 x 512 with K = 4096,
- 3 slices for 1024 x 1024 x 1024,
- a single slice for 4096 x 4096 x 4096.

Sums simulated in those slices give cuBLAS's results bit for bit. For a small C the slices write
partial products and `splitKreduce_kernel` adds them. Otherwise the slices of a tile add to C
one after the other inside the product kernel (CUTLASS's serial split-K).

Ember's ordered slices are that second form. With `ordered`, `_gemm_async_kernel` runs slice s
of each tile in plane s of the grid. Every tile of C has a lock. The lock is an int32 with the
number of the slice whose turn it is. The locks are in a buffer that the launch creates and
fills with zeros.

A block that has its sums waits until the lock shows its slice. Then it writes (slice 0) or adds
(the others) its sums to C, and stores the next number in the lock. Two details make this
correct on a GPU:

- The first-level caches of two multiprocessors are not coherent. A block could read C or
  the lock from its own cache, from before another block's write. Both loads bypass the
  cache (`ld.volatile` in the PTX).
- The writes to C must be visible before the next slice runs: a memory fence (`membar.gl`)
  comes before the store to the lock.

Without both, 8 slices lost updates within 40 rounds of one product. With either one the test
passed. Ember keeps both. The output writer of a convolution adds the bias in
its store, which every slice would repeat, so convolutions keep partial products
(`Output.SLICES`).

#### Resetting locks during graph replay

The [SD19 MLP](results.md) exposed a stall in Ember 0.3.7 on the second
FP32 replay. The first layer multiplies a batch of 128 by a transposed
1024 × 16384 weight matrix. A later operation can reuse the storage for
the locks. A stale value can leave the next product waiting indefinitely.

On Mojo 1.2.0, a minimal [captured step](gpu-training.md#step-capture)
allocated its own buffer, called `enqueue_fill(0)`, copied the value out
and wrote 77. Replay one returned zero. Later replays returned 77.
The same test with a non-owning buffer view returned zero every time.
Ember now records an explicit `_zero_slice_locks` kernel before each
ordered product so the reset runs on every replay.

The largest error of a product, relative to its largest element, for equal elements and for
random ones in [0, 1):

| Product (float32) | One sum per thread | Now | cuBLAS |
| ----------------- | -----------------: | --: | -----: |
| `matmul_tn` 128 x 784 x 4096 | 3.4e-5, 2.8e-6 | 3.7e-6, 4.4e-7 | 3.7e-6, 4.4e-7 |
| 512 x 512 x 4096 | 3.4e-5, 2.6e-6 | 3.7e-6, 3.4e-7 | 3.7e-6, 3.5e-7 |
| 32 x 4096 x 4096 | 3.4e-5, 3.2e-6 | 8.1e-6, 1.5e-6 | 8.2e-6, 1.1e-6 |
| 1024 x 1024 x 1024 | 1.1e-5, 1.6e-6 | the same | 3.3e-6, 5.5e-7 |
| 1024 x 1024 x 8192 | 4.8e-5, 3.6e-6 | the same | 9e-8, 9.9e-7 |
| 2048 x 2048 x 16384 | 1.2e-4, 6.1e-6 | the same | 2.1e-5, 2.5e-6 |
| 4096 x 4096 x 4096 | 3.4e-5, 3.1e-6 | the same | 3.4e-5, 3.0e-6 |

Products on 128 x 128 tiles stay one sum per thread. That tile is bound by its arithmetic, so
slices only add blocks and took 16 to 34% longer. cuBLAS, which slices 1024 x 1024 x 1024 three
times, takes 11% longer than Ember there. Block sums inside the kernel cost more still. Both are
in [what was tried](gpu-dead-ends.md).

The slices are also faster, since the small tiles they replace waited for memory with few
blocks per multiprocessor. Thousands of cycles with cold caches, before, now, and PyTorch:

| Product | Before | Now | PyTorch | Now against PyTorch |
| ------- | -----: | --: | ------: | ------------------: |
| `matmul_tn` 128 x 784, K = 1024 | 70.4 | 67.8 | 105.2 | -36% |
| K = 2048 | 132.0 | 109.4 | 108.3 | +1.0% |
| K = 4096 | 254.0 | 189.5 | 193.0 | -1.8% |
| K = 8192 | 498.9 | 346.4 | 358.2 | -3.3% |
| K = 16384 | 989.6 | 665.3 | 644.8 | +3.2% |
| 256 x 256, K = 4096 | 202.8 | 141.3 | 141.1 | +0.1% |
| K = 16384 | 782.9 | 486.2 | 425.9 | +14% |
| 512 x 512, K = 4096 | 497.0 | 460.1 | 425.4 | +8.2% |
| K = 8192 | 991.5 | 869.3 | 787.4 | +10% |
| `matmul_nt` 256 x 512, K = 2048 | 224.9 | 164.7 | 251.8 | -35% |
| 64 x 2048, K = 4096 | 336.4 | 256.7 | 284.6 | -9.8% |
| 128 x 640, K = 4096 | 301.6 | 170.0 | 197.3 | -14% |
| 200 x 300, K = 5000 | 223.4 | 203.7 | 246.3 | -17% |
| 32 x 4096, K = 4096 | 424.7 | 429.7 | 430.6 | -0.2% |
| 192 x 192, K = 1024 (partial products) | 49.1 | 39.7 | 52.9 | -25% |
| K = 4096 | 170.1 | 84.5 | 125.0 | -32% |
| 128 x 320, K = 4096 (partial products) | 200.1 | 93.1 | 154.8 | -40% |
| 150 x 250, K = 4096 (partial products) | 220.9 | 119.6 | 118.5 | +0.9% |

The products of the first sweep take the same cycles as before, within 2%. In wall time a [128 x
784] product with K = 4096 went from 91 to 70 µs. The buffer of the locks and its fill cost less
than the slices save.

Still more than 5% behind cuBLAS: 512 x 512 from K = 2048 (7 to 10%) and 256 x 256 with
K = 16384. cuBLAS runs them on 128 x 64 tiles, a shape the `cp.async` kernel does not have
yet.

A slice that waits is not free. Its block keeps one thread polling the lock, and that thread
takes instruction slots from the warps of its multiprocessor that still work. When the slices of
a tile follow each other in time, as with many tiles and few multiprocessors, at most one waits.
When they all run at once, all but one wait. With fewer than 16 tiles of 64 x 64, partial
products are up to 25% faster than ordered slices, and the rule uses them.
