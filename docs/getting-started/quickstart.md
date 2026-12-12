# Quickstart

This page shows the three main parts of Ember: tensors, matrix products and layers. The code
comes from [`docs/snippets/quickstart.mojo`](https://github.com/nico-byte/ember/blob/master/docs/snippets/quickstart.mojo).
The documentation build compiles and runs that file, so the examples stay correct.

Run the full file:

```sh
uv run mojo run -I . docs/snippets/quickstart.mojo
```

## Tensors

```mojo
--8<-- "docs/snippets/quickstart.mojo:tensors"
```

A new tensor is zero-initialized. `rand()` fills it with uniform values. You read and write
one element with `t[i, j]`. The [tensors guide](../guide/tensors.md) explains views, copies
and NumPy data.

## Matrix products

```mojo
--8<-- "docs/snippets/quickstart.mojo:matmul"
```

`matmul` follows `torch.matmul`. `matmul_nt(a, w)` calculates `a @ w.T`. Use it when the
right operand is stored as `[out, in]`, as a layer weight is. The
[matmul guide](../guide/matmul.md) gives all shape rules.

## A layer

```mojo
--8<-- "docs/snippets/quickstart.mojo:layer"
```

`Linear` stores its weight as `[out_features, in_features]`, as `torch.nn.Linear` does. To
train a network, continue with [Training a network](../guide/training.md).

## On the GPU

`a.gpu()` copies a tensor to the GPU, and each operation runs on the device of its tensors.
[The GPU](../guide/gpu.md) shows devices, matrix products on the tensor cores and how to
measure time.
