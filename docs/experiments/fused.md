# Fused formulas

[`benchmarks/fused/fused.mojo`](https://github.com/nico-byte/ember/blob/master/benchmarks/fused/fused.mojo)
times formulas that a model or a training loop computes for every element: activations, loss
terms, a normalization and an optimizer step. Each is written twice. As tensor operators it
runs one loop, and writes one temporary tensor, for each operator. As a
[`map`](../guide/tensors.md#a-formula-in-one-pass) call it runs one loop, or one GPU kernel.

[`fused_torch.py`](https://github.com/nico-byte/ember/blob/master/benchmarks/fused/fused_torch.py)
times the same formulas in PyTorch in three forms:

- as operators,
- as the built-in function, where PyTorch has one,
- as the operators through `torch.compile`, which fuses them when the program runs.

[`fused_compile.py`](https://github.com/nico-byte/ember/blob/master/benchmarks/fused/fused_compile.py)
times four of them from Python: as NumPy operations and through
[`ember.compile`](../getting-started/python.md#your-own-formulas), which turns the Python
function into a `map` formula.

## The formulas

| Formula | Reads | Per element |
| ------- | ----- | ----------- |
| GELU, tanh form | 1 tensor | `0.5 x (1 + tanh(0.798 (x + 0.0447 x³)))` |
| SiLU | 1 tensor | `x sigmoid(x)` |
| Mish | 1 tensor | `x tanh(log(1 + eˣ))`, computed as `x u / (u + 2)` with `u = eˣ (eˣ + 2)` |
| Squareplus | 1 tensor, 1 scalar | `(x + sqrt(x² + b)) / 2` |
| Huber loss terms | 2 tensors, 1 scalar | `d² / 2` if `d < delta`, else `delta (d - delta / 2)`, with `d = abs(p - t)` |
| Focal loss terms | 2 tensors, 1 scalar | `alpha_t (1 - p_t)² ce` from a logit and a target: a sigmoid, an `exp` and a `log` |
| Normalization | 5 tensors, 1 scalar | `(x - mean) / sqrt(variance + eps) * gamma + beta` |
| AdamW step | 4 tensors, 5 scalars | Both moments and the parameters, in place: one formula with three results |
| GELU with gradient | 1 tensor | The forward and the backward pass of `sum(gelu(x))` on the tape |

The scalars (`b`, `delta`, `alpha`, `eps`, the learning rate) are variables of the program,
not constants of the formula: `map` passes them to the loop. A formula in Mojo:

```mojo
def huber[
    w: Int
](p: SIMD[F32, w], t: SIMD[F32, w], delta: SIMD[F32, w]) -> SIMD[F32, w]:
    var d = abs(p - t)
    return d.lt(delta).select(0.5 * d * d, delta * (d - 0.5 * delta))

var losses = map[huber](predictions, targets, delta)
```

Ember's operators cannot express Mish, the Huber terms or the focal terms: it has no `exp`,
`log`, `abs` or comparison for tensors. The square roots of the operator forms are
`x ** 0.5`, which runs the square root. For these, `map` is the only form, and the table has
no operator time. The gradient case uses `ember.autograd.map[gelu, gelu_grad]`, which takes
the derivative as a second formula.

## Run

```sh
make fused                                             # all sizes, CPU and GPU
uv run mojo run -I . -D N=1048576 benchmarks/fused/fused.mojo
uv run python benchmarks/fused/fused_torch.py          # or with the element count
uv run python benchmarks/fused/fused_compile.py        # needs the installed package
uv run mojo build -I . benchmarks/fused/adam.mojo -o adam && ./adam
```

The last line is a second program: [an optimizer as a formula](#an-optimizer-as-a-formula).

Both programs print a table of two numbers. The first is microseconds per call, as the best
of 8 rounds of about 20 ms after 0.5 s of calls that do not count. The second is the largest
error of the fused result against the formula in float64 over 4,096 elements. The inputs are
random float32 values.

Warm up each case before timing so the GPU can return to its operating clock.

### An optimizer as a formula

`benchmarks/fused/adam.mojo` compares the built-in `Adam` with the same step as one formula
with three results. The formula has the operations of the built-in step in the same order.
The program computes the bias corrections on the host and passes them as scalars:

```mojo
--8<-- "benchmarks/fused/adam.mojo:formula"
```

```mojo
--8<-- "benchmarks/fused/adam.mojo:step"
```

### From Python

With the wheel installed, run `python benchmarks/fused/fused_compile.py`.
The CPU benchmark compares NumPy operations on float32 arrays with
`ember.compile`, both with a new result array and with `out=`.

See the [GPU playbook](../performance/gpu-playbook.md) for the measurement protocol and the [results index](../performance/results.md) for versioned reports.
