# Benchmarks

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](results.md) for comparisons by GPU and build.

This page has two sweeps of the matrix product, one on the CPU and one on the GPU. Each
multiplies square float32 matrices of 50 sizes from 200 to 3973.

The CI build of this site does not run the benchmarks, because the results depend on the
machine. The numbers below come from one machine on one day.

## Machine

- CPU: AMD Ryzen 7 9850X3D (Zen 5, 8 cores, 16 threads, AVX-512).
- GPU: NVIDIA RTX 5060 Ti (16 GB), driver 621.40.
- Software: Ubuntu on WSL 2 and Mojo 1.2.0. The GPU sweep used PyTorch 2.15.0 (CUDA 13.2).

## Matrix product on the CPU

### Method

`make bench` runs
[`benchmark_matmul.mojo`](https://github.com/nico-byte/ember/blob/master/benchmark_matmul.mojo).
It compares Ember with NumPy and PyTorch.

- Each call gets new random inputs. Thus no library can keep a result or a packed operand
  in the cache from the call before.
- Each library runs with one thread for each physical core and with one thread for each
  logical core. The table shows the faster of the two.
- NumPy with BLIS and zentorch ran in a separate Python script with the same method.

### Results

Mean GFLOP/s in each size range:

| Sizes     | Ember | NumPy (OpenBLAS) | NumPy (BLIS) | PyTorch (MKL) | zentorch[^zen] |
| --------- | ----: | ---------------: | -----------: | ------------: | -------------: |
| 200-1000  |   590 |              400 |          417 |           533 |            787 |
| 1000-2400 |  1348 |             1029 |         1060 |           771 |           1332 |
| 2400-4000 |  1585 |             1375 |         1179 |           973 |           1549 |

![GFLOP/s by matrix size](../assets/benchmark_results.svg)

### Discussion

- **zentorch** is clearly faster below a size of about 700. Between 700 and 2900, Ember and
  zentorch change places, and the difference is in the run-to-run noise of about 10 %. Above
  2900, Ember is faster at each size.
- **Small sizes.** The OpenMP threads of zentorch wait actively ("spin") for a short time
  between calls. The threads of Ember, from Modular's `max` runtime, sleep and must wake up.
  For small products, this wake-up time is a large part of the total time.
- **NumPy with BLIS** used conda-forge BLIS 2.1. That version does not detect Zen 5, so it
  ran with `BLIS_ARCH_TYPE=skx`.

[^zen]: zentorch 2.15, AMD's ZenDNN plugin for PyTorch, with `ZENDNNL_MATMUL_WEIGHT_CACHE=0`. With its default settings, `torch.ops.zentorch.zentorch_mm` and the `torch.compile` backend treat B as a constant weight. They repack B in place and keep it in a cache, with its address as the key. This changes B, and a new tensor at a used address gets wrong results. In our tests, 5 to 10 of 20 calls with new inputs were wrong. Thus the numbers in default mode do not give a fair comparison.

### Run it yourself

```sh
make bench
```

The script prints a table and writes `benchmark_results.svg`. To compare with the numbers
above, close other programs, and run the benchmark two or three times.

## Matrix product on the GPU

### Method

`make bench-gpu` runs
[`benchmark_matmul_gpu.mojo`](https://github.com/nico-byte/ember/blob/master/benchmark_matmul_gpu.mojo).
It compares Ember with PyTorch, which calls cuBLAS. Each library runs in float32 and in TF32
(`set_float32_matmul_precision`, "highest" and "high").

- A call on the GPU returns before its kernel ends. Thus the timer runs over a row of products
  that follow each other, and the row ends with one synchronization. A row has 4 to 2,000
  products. The program sets the number so that a float32 row takes about 30 ms.
- Each size and precision gets 10 rows for each library. Ember and PyTorch take turns row by
  row.
- Each row gets new inputs, which the library makes on the GPU. The products of one row read
  the same two inputs.
- The timer for PyTorch runs in Python. Thus the call from Mojo into Python does not count.
- Before each row, the program brings the card to its full clock.

### The clock of the card

The card changes its clock with the load, and the speed of a product follows the clock. The
test was a loop of TF32 products of size 2048:

- With 50 products for each synchronization, the clock stayed at about 2,830 MHz. The card drew
  137 W.
- With a synchronization after each product, the card changed between that clock and about
  1,575 MHz at 46 W. It kept one clock for seconds to tens of seconds.

In a second test, each product had a pause of 1 ms after it. The card lowered its clock 0.3 to
0.5 s after the start of the pauses. It then needed 0.9 to 1.7 s of products without pauses to
get the full clock back.

The card was at 46 °C at the low clock and at most 63 °C at the full clock. Its power limit is
180 W.

A first form of the benchmark timed each product alone, with a synchronization after each. The
card then changed its clock during the run, and the speed at one size differed by a factor of
1.6 between two passes.

Thus the program measures a reference product before each row: 20 cuBLAS products of size 1024
in TF32. If the reference is more than 20% slower than the fastest one before, the program runs
products without pauses for 0.2 s and measures again. The program counts a row that does not
get the full clock in 5 s. In the run below, that count was 0 of 2,000 rows.

The numbers are thus for the card at its full clock. A program that has pauses between its
kernels gets the low clock, with Ember and with PyTorch.

### Results

Mean GFLOP/s in each size range:

| Sizes     | Ember, float32 | PyTorch, float32 | Ember, TF32 | PyTorch, TF32 |
| --------- | -------------: | ---------------: | ----------: | ------------: |
| 200-1000  |          7,089 |            6,848 |      10,446 |        11,035 |
| 1000-2400 |         11,806 |           12,842 |      19,776 |        20,417 |
| 2400-4000 |         12,878 |           13,211 |      22,387 |        22,458 |

![GFLOP/s by matrix size on the GPU](../assets/benchmark_gpu_results.svg)

Three runs gave the same picture. The means of the two larger ranges differed by at most 4%
between the runs.

### Discussion

- **TF32.** From a size of 1432, Ember is between 3% slower and 1% faster than cuBLAS at each
  size. TF32 is 1.7 times as fast as float32 in the largest range.
- **float32 and the row length.** Ember's float32 kernel copies and stores 16 bytes at a time
  when each row is a multiple of 4 elements long. For other rows it copies 4 bytes at a time.
  From 1432, Ember gets 14,300 to 15,800 GFLOP/s at the sizes that are multiples of 4. That is
  9 to 24% faster than cuBLAS, except at 2048, where Ember is 5% slower. At the other sizes
  Ember gets 10,100 to 13,400 GFLOP/s. It is slower than cuBLAS at 24 of these 25 sizes, by 2
  to 25%. The speed of cuBLAS changes with the size too, from 11,400 to 16,000 GFLOP/s, but not
  with this rule. In TF32 the row length makes no such difference.
- **Sizes from 600 to 1400.** Ember is much slower at some sizes. In TF32 these are 816 (38%),
  1124 (20%) and 893 (17%). In float32 they are 1047 (36%), 893 (23%), 1201 (20%) and 1278
  (18%), which are not multiples of 4. We did not look for the other causes.
- **Sizes below 600.** The time to start a kernel is most of the time of a product. One product
  of size 200 takes about 15 µs in each library. The values vary much. The mean of a size was
  as low as 0.47 times its best row, and the faster library changed between the runs.

The [GPU speed page](gpu-speed.md) compares single kernels in cycles, which do not depend on
the clock.

### Run it yourself

```sh
make bench-gpu
```

The script needs a PyTorch with CUDA. It takes about two minutes. It prints the mean and the
best row for each size, and then the table above. It also prints the number of rows that did
not start at the full clock. It writes `benchmark_gpu_results.svg`.
