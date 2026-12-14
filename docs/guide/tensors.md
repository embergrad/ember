# Tensors

`Tensor[dtype]` is an N-dimensional array of one element type, for example
`Tensor[DType.float32]`. Its elements are in row-major (C) order. The
[reference](../reference/tensor.md) lists every method. A tensor is in host memory unless you
move it: [The GPU](gpu.md) shows tensors on a GPU.

## Create a tensor

| Code                                    | Result                                                 |
| --------------------------------------- | ------------------------------------------------------ |
| `Tensor[F32](2, 3)`                     | Shape [2, 3], all zeros.                               |
| `Tensor[F32]([2, 3, 4])`                | Shape [2, 3, 4], all zeros.                            |
| `Tensor[F32]([2, 3], fill=1.0)`         | Shape [2, 3], all ones.                                |
| `Tensor[F32].scalar(5.0)`               | Shape [], one element.                                 |
| `Tensor[F32].uninitialized([2, 3])`     | Shape [2, 3], contents not defined.                    |
| `from_numpy[F32](array)`                | A copy of a NumPy array, converted to `F32` if needed. |

Use `uninitialized` only when your code writes every element before it reads one. It saves
the time to write zeros. Ember uses it for matmul outputs.

Fill an existing tensor with `t.fill(value)` or `t.rand()`. `rand()` gives uniform values in
[0, 1). To make the values repeatable, call `std.random.seed(n)` first.

## Read and write elements

```mojo
var t = Tensor[F32](2, 3)
t[1, 2] = 4.0
print(t[1, 2], t.shape(), t.rank(), len(t))  # 4.0 [2, 3] 2 6
```

For contiguous CPU tensors, `t.load(i)` and `t.store(i, value)` read and write
the element at row-major index `i`. Both check bounds relative to the view.

## Memory and views

The memory of a tensor is reference-counted. `t.view()` and `t.slice(i, j, rows, cols)` share
it without a copy and keep it alive. Thus a view stays valid after `t` is destroyed, e.g.
when a function returns a slice of a local tensor. `t.copy()` makes a deep copy.

Kernels take the pointer `t.unsafe_ptr()`. It carries the origin of `t`, so Mojo keeps `t`
alive while the pointer is used, and it is mutable only if `t` is. It does no bounds check.
Kernels take pointers of any origin, e.g. `MutPointer[Scalar[dtype], _]`. Two mutable pointers
to one tensor in one call are an error. Use the in-place kernel, e.g. `binary_inplace`.

`Tensor.unsafe_from_pointer(ptr, layout)` makes a tensor over memory that it does not keep
alive. Ember uses it inside kernels, for packed buffers and views that only live during the
call.

## Arithmetic

`+`, `-`, `*`, `/` and `**` operate elementwise on two tensors, or on a tensor and a scalar.
The loops use SIMD.

!!! warning "No broadcasting"
    Tensor arithmetic checks shapes and devices before running. For example,
    `[2, 3] + [3]` raises a shape error.

### A formula in one pass

Each operator runs its own loop and writes a new tensor. A formula written with operators
therefore reads and writes memory once per operation: GELU in its tanh form,
`0.5 * x * (1 + tanh(0.798 * (x + 0.0447 * x³)))`, is nine loops and eight temporary tensors.
`map` from `ember.ops` takes the formula as a function and compiles it into one loop, or
into one kernel on a GPU. It reads each input once and writes the result once.

```mojo
--8<-- "examples/quickstart.mojo:formula"
```

```mojo
--8<-- "examples/quickstart.mojo:map"
```

See the [kernel measurements](../performance/gpu-elementwise.md#map) for the effect of fusion.

- The formula takes and returns SIMD vectors of the element type, of any width `w`. The
  CPU loop calls it with the SIMD width of the machine, and with width 1 for the last
  elements. A GPU thread calls it with 4 elements of float32. It can call other such
  functions: `tanh`, `sigmoid`, `relu` and `log` from `ember.kernels.cpu.activation`, the
  functions of `std.math` (`exp`, `log1p`, `sqrt`), and your own. Take `log` from Ember.
  The library's `log` is off by 40,000 ulp next to 1 on the GPU and does not get faster
  with threads on the CPU ([measurements](../performance/gpu-elementwise.md#log)).
- A formula takes one to eight values. The first is a tensor. Each of the others is a tensor of
  the same shape on the same device, or a scalar: a `Scalar` of the element type or a `Float64`.
  The formula gets a scalar in every lane of a vector. Out-of-place `map` packs
  strided tensors before evaluation. In-place `map_` and tape formulas require
  contiguous tensors. The formula does not broadcast tensor inputs.
- A number that is only known at run time is a scalar argument. The formula is a
  compile-time parameter of `map`, so it cannot read a variable of the function that calls
  `map`: the compiler rejects that. A learning rate or a threshold comes in as a value, as
  `lr` above. A number that is known when the program is compiled can stand in the formula.
- `map_` writes the result into its first tensor and makes no new one.
- A formula can have two, three or four results. It returns them as a tuple. `map_` writes
  them into its first tensors in one pass, and `map` returns them as new tensors. Such a
  formula takes up to 12 values. The outputs of `map_` must not share memory. See
  [A formula with several results](#a-formula-with-several-results).
- On the tape, `ember.autograd.map` records a formula of one to three inputs together
  with its derivatives: `map[f, df](tape, x)`, `map[f, da, db](tape, a, b)` and
  `map[f, da, db, dc](tape, a, b, c)`. Each derivative is a formula of the same inputs. The
  backward pass multiplies the gradient by it, one pass for each input that needs a
  gradient.
- From Python, `ember.compile` turns a Python function into such a formula, works out
  its derivatives and compiles both at the first call: see
  [Your own formulas](../getting-started/python.md#your-own-formulas).

### A formula with several results

An optimizer step changes more than one tensor. SGD with momentum writes the parameter and
the velocity, and Adam writes the parameter and two averages. One `map_` for each tensor
reads the shared inputs again for each pass. A formula that returns a tuple gives `map_`
all the results at once:

```mojo
--8<-- "examples/quickstart.mojo:formula2"
```

```mojo
--8<-- "examples/quickstart.mojo:map2"
```

`map_` writes the first result into its first tensor, the second into its second, and so
on. The other values are inputs: tensors or scalars, as for one result. Each step of the
loop loads all its values before it stores a result. Thus the new parameter above uses the
new velocity `v2`, and a result can also use the old elements of every output.

`map` takes the same formula and writes none of its values. It returns a tuple of new
tensors, one for each result:

```mojo
--8<-- "examples/quickstart.mojo:map2new"
```

A formula has at most four results. An AMSGrad step has four: the parameter, two averages
and the largest second average.

An Adam step can update the parameter and both moments in one formula. See
[Several outputs](../performance/gpu-elementwise.md#several-outputs).

The [fused formulas experiment](../experiments/fused.md) times nine formulas, from
activations to an AdamW step, against PyTorch and `torch.compile`.

## Shapes

| Mojo operation | Storage behavior |
| --- | --- |
| `view()` | Shares the buffer and preserves the layout. |
| `view(shape)` | Shares contiguous storage. The element count must stay the same. |
| `slice(i, j, rows, cols)` | Shares a rectangular region and preserves both strides. |
| `permute(axes)` | Shares storage and reorders the shape and strides. Each axis must appear once. |
| `squeeze()`, `squeeze(axis)` | Shares storage and removes all singleton axes or a selected singleton. |
| `unsqueeze(axis)` | Shares storage and inserts a singleton axis at the output position. |
| `contiguous()` | Shares an already contiguous buffer or copies a strided tensor into row-major order. |
| `clone()`, `copy()` | Make independent row-major copies. Use `clone()` for recoverable errors. |
| `reshape(shape)` | Makes an independent row-major copy with the same element count. |
| `T()`, `transpose(axis1, axis2)` | Make independent contiguous copies on CPU and GPU. |

## Views

A view keeps its tracked storage alive, even when the original tensor goes
out of scope. Writes through the view are visible through other aliases.
`storage_offset()` counts elements from the start of the tracked buffer.
For example, slicing a 4 × 6 matrix at row 1, column 2 gives offset 8.
Moving down one more row in that view gives offset 14. An empty slice
keeps its parent's offset. Tensors made with `unsafe_from_pointer` have no
tracked base and raise an error when queried for their storage offset.

A single row can be contiguous even when a multi-row slice has gaps.
Out-of-place tensor arithmetic and activations accept strided reads. They
pack strided operands into contiguous temporaries on the same device.
In-place arithmetic still requires contiguous operands.
Use `clone()` when writes to the result must leave the source unchanged.

`copy_from` accepts equal shapes, including permuted views on CPU and GPU.
Copying an identical layout at the same address does nothing.
Other overlaps raise an error before any write, including when a destination
row overlaps a different source row. Disjoint slices of one buffer can
copy directly between each other.

### Views in Python

`ember.Tensor` exposes the same view and copy rules. Use `stride()` for
element steps and `.T` for the matrix transpose. A single `-1` in a Python
view or reshape tells Ember to infer that dimension when unambiguous.

```python
import ember

x = ember.Tensor.zeros((2, 3, 4))
y = x.permute(2, 0, 1).unsqueeze(0)
assert y.shape == (1, 4, 2, 3)
assert y.squeeze(0).stride() == (1, 12, 4)
packed = y.contiguous()
assert packed.is_contiguous()
```

On a tape, the same layout operations propagate gradients to the input.
Tape `reshape` can share contiguous storage. Use `clone()` for an independent
copy and `detach()` to stop the gradient while sharing data. See
[gradient controls](../autograd/design.md#gradient-controls).

## NumPy

The NumPy functions are in `ember.interop`, so that `ember` itself does not import Python:

```mojo
from ember.interop import from_numpy, numpy_view
```

`from_numpy[F32](array)` accepts an array of any dtype and memory order. NumPy converts it to
the dtype of the tensor and to C order first. Then Ember copies it in one block.

`numpy_view[F32](array)` makes no copy. The tensor reads and writes the memory of the array,
with its shape and strides, so a transposed array becomes a strided view. The dtype must
match. The view keeps the array alive, so it stays valid when Python drops the array. The
Python package uses it to run the matmul
on NumPy arrays without copies.

To get data out, the tests copy the memory into a NumPy array. See `_to_numpy` in
[`test/mojo/nn_test.mojo`](https://github.com/nico-byte/ember/blob/master/test/mojo/nn_test.mojo).
