# Benchmarks

## Method

`make bench` runs
[`benchmark_matmul.mojo`](https://github.com/nico-byte/ember/blob/master/benchmark_matmul.mojo).
It multiplies square float32 matrices of sizes from 200 to 3973 and compares Ember with NumPy
and PyTorch.

- Each call gets new random inputs. Thus no library can keep a result or a packed operand
  in the cache from the call before.
- Each library runs with one thread for each physical core and with one thread for each
  logical core. The table shows the faster of the two.
- NumPy with BLIS and zentorch ran in a separate Python script with the same method.

The CI build of this site does not run the benchmark, because the result depends on the
machine. The numbers below come from one machine on one day.

## Machine

AMD Ryzen 7 9850X3D (Zen 5, 8 cores, 16 threads, AVX-512), Ubuntu on WSL 2, Mojo 1.2.0.

## Results

Mean GFLOP/s in each size range:

| Sizes     | Ember | NumPy (OpenBLAS) | NumPy (BLIS) | PyTorch (MKL) | zentorch[^zen] |
| --------- | ----: | ---------------: | -----------: | ------------: | -------------: |
| 200-1000  |   590 |              400 |          417 |           533 |            787 |
| 1000-2400 |  1348 |             1029 |         1060 |           771 |           1332 |
| 2400-4000 |  1585 |             1375 |         1179 |           973 |           1549 |

![GFLOP/s by matrix size](../assets/benchmark_results.svg)

## Discussion

- **zentorch** is clearly faster below a size of about 700. Between 700 and 2900, Ember and
  zentorch change places, and the difference is in the run-to-run noise of about 10 %. Above
  2900, Ember is faster at each size.
- **Small sizes.** The OpenMP threads of zentorch wait actively ("spin") for a short time
  between calls. The threads of Ember, from Modular's `max` runtime, sleep and must wake up.
  For small products, this wake-up time is a large part of the total time.
- **NumPy with BLIS** used conda-forge BLIS 2.1. That version does not detect Zen 5, so it
  ran with `BLIS_ARCH_TYPE=skx`.

[^zen]: zentorch 2.15, AMD's ZenDNN plugin for PyTorch, with `ZENDNNL_MATMUL_WEIGHT_CACHE=0`. With its default settings, `torch.ops.zentorch.zentorch_mm` and the `torch.compile` backend treat B as a constant weight. They repack B in place and keep it in a cache, with its address as the key. This changes B, and a new tensor at a used address gets wrong results. In our tests, 5 to 10 of 20 calls with new inputs were wrong. Thus the numbers in default mode do not give a fair comparison.

## Run it yourself

```sh
make bench
```

The script prints a table and writes `benchmark_results.svg`. To compare with the numbers
above, close other programs, and run the benchmark two or three times.
