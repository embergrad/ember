# How the matmul works

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](results.md) for comparisons by GPU and build.

The 2D kernel follows the BLIS design [^blis] [^goto]. It started from
[YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo). Batched and 1D products
call the same 2D kernel for each matrix.

The code is in two layers. [`ember/ops/matmul.mojo`](https://github.com/nico-byte/ember/blob/master/ember/ops/matmul.mojo) has the
shape rules of `matmul`, `matmul_nt` and `matmul_tn` and checks the operands. The kernel is in
[`ember/kernels/cpu/`](https://github.com/nico-byte/ember/blob/master/ember/kernels/cpu), which is internal:

| File            | Contents                                                          |
| --------------- | ----------------------------------------------------------------- |
| `gemm.mojo`     | `gemm`, the entry point. The macro kernel and the micro kernel.    |
| `pack.mojo`     | Packing of A and B into panels, and the transposed packing for A^T and B^T. |
| `schedule.mojo` | The number of threads, and the split of C into thread blocks.      |
| `tuning.mojo`   | `matmul_params` (the register tile) and `cache_block_sizes`.       |
| `intmath.mojo`  | Rounding, integer square root and log2 for block sizes.            |

## The loops

C = A B, with A of shape [M, K] and B of shape [K, N]. The kernel divides the work in five
loops:

```text
for each column block of C, width nc          (one block for each worker)
  for each K block, depth kc
    pack B[kc, nc] into nr-column panels      (B panels stay in L1)
    for each row block of C, height mc
      pack A[mc, kc] into mr-row panels       (A block stays in L2)
      for each nr-column panel of B           (macro kernel)
        for each mr-row panel of A
          C[mr, nr] += A_panel @ B_panel      (micro kernel, in registers)
```

## The micro kernel

The micro kernel calculates one tile of C with `mr x nr` elements. It keeps the full tile in
vector registers while it goes through K. For each step of K, it:

1. loads `nr / w` vectors from the B panel (`w` is the SIMD width),
2. broadcasts one value of A for each of the `mr` rows,
3. does `mr * nr / w` fused multiply-adds.

`matmul_params` calculates the tile from the SIMD width and the number of vector registers. On
AVX-512 (32 registers of 16 float32 values), the tile is 5 x 80. The 25 accumulators use 25
registers, and the B vectors and the A value use the rest.

## Packing

The kernel copies blocks of A and B into buffers before it uses them. This is "packing".

- **A** goes into row-major panels of `mr` rows. Each panel row is a plain copy of a row of A.
- **B** goes into panels of `nr` columns. Within a panel, the `nr` values of one row of B are
  next to each other.

After packing, the micro kernel reads both operands in order, with no stride, from memory
that is in the cache.

For `matmul_nt`, the stored matrix is B transposed. The packing reads `w x w` tiles from it,
transposes each tile in registers with `log2(w)` rounds of interleave operations, and writes
the rows of the panel. Thus `a @ b.T` costs the same as `a @ b`.

For `matmul_tn`, the stored matrix is A transposed. The packing of A reads each column of A
as a contiguous row of A^T. The A block is small (`mc x kc`), so this costs little. `a.T @ b`
is the weight gradient of a linear layer, dW = dyᵀ x.

The `_into` forms take `accumulate=True`. Then the first K block also adds to C, so the call
calculates C += A B. Without it, the first K block overwrites C, and C is never read.

## Long sums

A float32 sum loses a little at every add. One sum over a long K loses the most when the
terms are alike: each add then rounds the same way. The micro kernel used to continue from
the values in C, so the K blocks made one sum over all of K. It now sums each block of `kc`
from zero and adds the block sum to C, as BLIS and OpenBLAS do. The largest error of a
product, relative to its largest element:

| Product (float32) | One sum | Block sums | NumPy (OpenBLAS) |
| ----------------- | ------: | ---------: | ---------------: |
| 64 x 64 x 65536, equal elements | 1.1e-4 | 0 | 0 |
| 64 x 64 x 65536, random in [0, 1) | 1.7e-5 | 1.1e-6 | 4.7e-7 |
| `matmul_tn` 128 x 784 x 4096, equal elements | 5.2e-5 | 0 | 0 |
| `matmul_tn` 128 x 784 x 4096, random in [0, 1) | 3.5e-6 | 3.3e-7 | 3.7e-7 |

The time is the same: the add to C moved from the start of a tile to its end.

A dot product and a matrix-vector product were one scalar sum in the element type. They are
now four vectors of partial sums, with 16-bit elements multiplied and added in float32:

| | Before | After |
| - | -----: | ----: |
| Dot product of 100,000 equal float32 elements, error | 9.0e-5 | 1.2e-6 |
| The same of random elements, error | 5.5e-6 | 3e-8 |
| The same in bfloat16, of halves (25,000) | 64 | 24,960, the nearest bfloat16 |
| Dot product of 100,000, time | 75 us | 3 us |
| 512 x 1000 times a vector, time | 670 us | 15 us |
| 3000 x 3000 times a vector, time | 12.1 ms | 1.3 ms |

The calling thread multiplies a matrix of up to 4 million elements row by row. A larger
matrix goes to the blocked product as a k x 1 matrix, on all cores. The first version
passed a dot product through the blocked product. That took 625 us for 100,000 elements:
packing and waking the workers cost more than the sum.

`sum_rows` adds 256 rows at a time and then adds that sum to the result. One sum over
100,000 random rows was off by 4.8e-6. In blocks it is off by 9e-7. The time is the same.

Convolutions of 16-bit elements on the CPU, forward and backward, are computed in float32
and rounded once. In bfloat16 the gradients were sums of rounded sums (one per task and
step). The bias gradient was a sum in bfloat16, which stops growing at 256 times the size
of its terms. For 256 images of 28 x 28 it came out 10% short. The float32 pass is also
faster, since the blocked product widens 16-bit operands anyway. A forward and backward
pass of 64 x 8 x 28 x 28 to 16 channels takes 1.7 ms, against 8.8 ms.

On the GPU, a float32 product whose K is not split is one sum per thread. `matmul_tn`
128 x 784 x 4096 of random elements was off by 2.8e-6 there, against 4.4e-7 for cuBLAS.
Block sums inside that kernel were measured and cost 9 to 42% of its speed.

Products with a long K on small tiles now run K in slices instead, as cuBLAS does. They are both
more accurate and faster. Products on 128 x 128 tiles are unchanged. [Ordered
slices](gpu-matmul.md#ordered-slices) has the method and the numbers.

## Block sizes from the cache

The block depth `kc` and the row block `mc` come from the analytical model of Low et al.
[^low]. The model uses the size and the associativity of the L1d and L2 caches:

- **kc**: one packed B panel (`kc x nr`) stays in L1 while the A panels go through it. It
  uses all ways of L1 but the ways that the streaming A panel needs.
- **mc**: the packed A block (`mc x kc`) stays in L2. It uses the ways that the B panel and
  the C tile do not need.

`cache_block_sizes` reads the cache sizes from Linux `sysconf` when the program starts. When
they are not known, for example on macOS, it uses a 32 KiB 8-way L1d and a 512 KiB 8-way L2.

## Threads

- Each matmul is one parallel region. The kernel divides C into a grid of blocks, one for
  each worker. Each worker has its own packing buffers. There is no synchronization during
  the product.
- The kernel chooses the shape of the grid. It tries each grid of at most one block for
  each worker and estimates the time of its largest block. The estimate is the area of the
  block (rows x columns of C, in whole `mr` and `nr` panels) plus 160 times its rows plus
  columns. The second term is the A and B that the block packs. Packing streams from
  memory, so one packed row or column costs as much as about 160 elements of C. The grid
  with the smallest estimate wins, even if it leaves a few workers idle.

  An example is the forward matmul of SD19, with C of shape [128, 1024] and 16 workers. With
  5 x 80 tiles, C has 26 x 13 panels. A 4 x 4 grid uses all workers, but 13 column panels do
  not divide by 4. Four workers then pack each column of the 67 MB weight. A 1 x 13
  grid packs each column once. It is 13 to 18% faster, although three workers have no
  block.

  The weight 160 comes from measurements on Zen 5. Smaller values picked tall grids such as 8 x
  2, which were up to 25% slower on square products.
- The worker count depends on the size. It costs time to wake the threads: about 40 us for
  2 workers and 75 us for 8 workers. A 64 x 64 product takes about 3 us on the calling
  thread. The kernel estimates the time for 1, 2, 4, ... workers and uses the fastest. Large
  products use one worker for each logical CPU.

## No zero-fill

The first K block writes C, and the next K blocks add to it. Thus the output does not need
zeros first, and `matmul` allocates it with `Tensor.uninitialized`.

[^blis]: F. G. Van Zee and R. A. van de Geijn, "BLIS: A Framework for Rapidly Instantiating BLAS Functionality", ACM TOMS 41(3), 2015.
## Build-time defines

The kernel selects its parameters itself. For experiments, three build-time
defines replace the automatic values. Give them to `mojo run` or `mojo build` with `-D`:

```sh
uv run mojo run -I . -D EMBER_WORKERS=8 -D EMBER_KC=256 my_program.mojo
```

| Define          | Replaces                                  | Default                                        |
| --------------- | ----------------------------------------- | ---------------------------------------------- |
| `EMBER_WORKERS` | The number of threads for each matmul.    | An estimate from the size, up to all logical CPUs. |
| `EMBER_KC`      | The K block depth `kc`.                   | From the L1d size and associativity.           |
| `EMBER_MC`      | The row block height `mc`.                | From the L2 size and associativity.            |

The values are compile-time constants. They apply to all matmuls in the program.

- Use the defaults first. Change one value at a time, and measure with `make bench`.
- `EMBER_WORKERS` set to the number of physical cores can help when other programs use the
  hyperthreads.
- A `kc` that is too large moves the B panel out of L1. The speed then falls quickly.

[^goto]: K. Goto and R. A. van de Geijn, "Anatomy of High-Performance Matrix Multiplication", ACM TOMS 34(3), 2008.
[^low]: T. M. Low, F. D. Igual, T. M. Smith and E. S. Quintana-Orti, "Analytical Modeling Is Enough for High-Performance BLIS", ACM TOMS 43(2), 2016.
