# GPU optimization notes

These observations explain choices in the current kernels. Revisit them on a
new architecture with the [tuning workflow](gpu-tuning.md). Publish timings
through the [benchmark suite](gpu-playbook.md#benchmark-inventory).

## Memory access and occupancy

- Read-only loads of individual float32 values produced PTX rejected by the
  assembler. Vector loads compiled to ordinary global loads. Check generated
  instructions before relying on cache hints.
- Register caps on large GEMM tiles caused spills. Extra pipeline stages can
  reduce the number of blocks that fit on a multiprocessor. Inspect both
  register allocation and shared memory before changing tile sizes.
- Staging output gradients in shared memory lets neighboring lanes reuse rows
  in direct convolution weight gradients. Direct global loads across channel
  planes lose that locality.
- A fitted cost model missed shape-specific tile choices. Keep separate
  validation shapes when tuning tile counts and split lengths.

## Reductions and numerical behavior

- Large unsplit float32 tiles already use most registers for accumulators.
  A second set for block sums can spill. Moving the totals to local memory
  adds traffic, and a branch can change instruction scheduling even when
  the branch is never taken.
- Ordered split-K blocks can spend instruction slots polling when they finish
  together. Consider partial products for those shapes. See
  [ordered slices](gpu-matmul.md#ordered-slices) for the numerical tradeoff.
- Adding half a unit before truncating to TF32 changes tie handling. Preserve
  the rounding rules in the [tensor core implementation](gpu-tensor-cores.md).
- Check NaNs, saturation, tiny inputs and subnormal outputs when testing
  alternative activation polynomials. Different dtypes and targets can
  require different implementations.

## Launch overhead

Mojo 1.2 limits storage of heterogeneous compiled kernel handles. See
[launching kernels](gpu-kernels.md#why-the-compiled-kernels-are-not-cached-by-ember)
and [step capture](gpu-training.md#step-capture).
