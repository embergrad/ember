# Matrix product on the GPU

`gemm[A, B, C]` computes C = A B (or C += A B) for a batch of products. `A` and `B` are operand
types. They say where element (row, k) of each matrix is. Thus one kernel serves plain matrices,
transposed ones and the gathers of a convolution. `C` says how to write a result. For plain
matrices the operand is `Strided`: offsets from two strides, with k either contiguous
(`K_CONTIGUOUS`) or not.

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
(register spills). One long SIMD vector made LLVM swap register halves at every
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

`_choose_async` uses the output shape and reduction length to select the tile and split.

1. 128 x 128 tiles if they give each multiprocessor two blocks, or one block when K is at
   least 512. Larger tiles read A and B less often. They never run in slices.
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
   kernel to combine their results. With longer K, use `SMALL` with K split for
   about 1.8 blocks per multiprocessor, in chunks of at least 64.
5. If those chunks would be longer than 1024, `SPLIT_64` for K up to 16384, and `MEDIUM`
   beyond, split for one block per multiprocessor.

Elements that are not 4 bytes wide, and operands that cannot copy whole tiles, use the older
kernel, `_gemm_kernel`. It stages the next tile in registers (the `STAGED_*` tiles).

## Ordered slices

One sum per thread over a long K loses accuracy: every add rounds, and when the terms are
alike each add rounds the same way. Over K = 4096 equal terms the sum is off by 9 times as
much as sums of 512 terms added afterwards.

For one matrix product where the 64 × 64 tile fills the GPU and the larger
tile was ruled out, Ember also uses eight ordered slices from K = 2048 up
to 4095 when the output tiles and their K steps are full. A 513 × 511
output at K = 2049 has partial tiles and keeps one sum.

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

Products on 128 x 128 tiles stay one sum per thread. That tile is bound by its
arithmetic. Splitting the work introduces more blocks and partial sums.

When the slices of a tile finish together, all but one block wait. Polling the
lock competes with the warps that still have work to do. For small grids the
selector can use partial products and a separate reduction instead. See
[GPU optimization notes](gpu-dead-ends.md).
