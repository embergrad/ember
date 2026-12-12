# Matrix products

Ember has these matrix product functions:

- **`matmul(a, b)`** follows [`torch.matmul`](https://pytorch.org/docs/stable/generated/torch.matmul.html).
- **`matmul_nt(a, b)`** calculates `a @ b.T` for 2D tensors, with no copy of `b.T`.
- **`matmul_into(c, a, b)`** and **`matmul_nt_into(c, a, b)`** write a 2D product into an
  existing tensor.

All raise an error when the shapes do not fit.

## Shape rules of `matmul`

| `a`            | `b`            | Result         | Operation                                        |
| -------------- | -------------- | -------------- | ------------------------------------------------ |
| [k]            | [k]            | []             | Dot product.                                     |
| [m, k]         | [k, n]         | [m, n]         | Matrix product.                                  |
| [k]            | [k, n]         | [n]            | Ember adds a 1 before `a`'s shape, then removes it. |
| [m, k]         | [k]            | [m]            | Matrix-vector product.                           |
| [..., m, k]    | [..., k, n]    | [..., m, n]    | Batched product. The batch dimensions broadcast. |

Batch dimensions broadcast as in NumPy. They align from the right, and a dimension of 1 or
a missing dimension repeats. For example, [8, 1, 64, 32] @ [5, 32, 16] gives
[8, 5, 64, 16].

```mojo
--8<-- "docs/snippets/quickstart.mojo:matmul"
```

## When to use `matmul_nt`

A layer stores its weight `W` as [out, in], and calculates `x @ W.T`. With `matmul`, you
must first make `W.T()`. That is a full single-threaded copy of `W`. For the first SD19 layer
(1024 x 16384), the copy takes about 20 ms. The product itself takes 3.5 ms.

`matmul_nt` reads `W` in its stored order while it packs the blocks for the kernel. The
result is the same, bit for bit. `nn.Linear` uses `matmul_nt` for its forward pass.

## Write into an existing tensor

`matmul_into(c, a, b)` and `matmul_nt_into(c, a, b)` write the product of two 2D tensors
into `c`. They do not allocate memory. Use them in a loop that uses the same output buffer
again, for example in a training step.

- The kernel overwrites `c` and does not read it first.
- `c` must not share memory with `a` or `b`.
- All three tensors must be contiguous.

The Python package uses these functions on the memory of NumPy arrays.

## Precision

The kernel adds in a different order from BLAS libraries, so the last bits of a float32
result can differ from NumPy or PyTorch. The tests accept a relative error of 1e-4.

## Speed

Small products run on the calling thread, and large products use all logical cores. The
[matmul design page](../performance/matmul-design.md) explains how the kernel works and
lists its [build-time defines](../performance/matmul-design.md#build-time-defines).

On a GPU, `matmul` runs on Ember's own kernels, in float32, TF32 or bfloat16.
[The GPU](gpu.md#matrix-products) shows how.
