"""Record an activation on the actual input used by its derivative."""

from ember.autograd.reshape import contiguous
from ember.autograd.tape import Tape, Value
from ember.ops._activation import (
    _F,
    _Formula,
    _activation,
    _as,
    _check_activation_dtype,
)
from ember.ops.map import Formula1, Formula2, Formula3, map
from ember.tensor import Tensor


def _record_activation[
    d: DType, //, options: Int, f: _Formula[options], df: _Formula[options]
](
    mut tape: Tape[d], name: String, x: Value, var attrs: List[Float64] = []
) raises -> Value:
    _check_activation_dtype[d](name)
    if tape._backward_done:
        raise Error(name, ": the backward pass already ran; call reset()")
    var saved = x if tape[x].is_contiguous() else contiguous(tape, x)
    var y = _activation[options, f](tape[saved], attrs)
    return tape.record(
        name,
        [saved],
        y^,
        _backward[d, options, df],
        attrs=attrs^,
        keeps=[saved],
        takes_uniform=True,
    )


def _seeded[
    d: DType, df: Formula1[_F], w: Int
](x: SIMD[d, w], seed: SIMD[d, w]) -> SIMD[d, w]:
    return (df[w](x.cast[_F]()) * seed.cast[_F]()).cast[d]()


def _seeded1[
    df: Formula2[_F], w: Int
](x: SIMD[_F, w], seed: SIMD[_F, w], a: SIMD[_F, w]) -> SIMD[_F, w]:
    return df[w](x, a) * seed


def _seeded2[
    df: Formula3[_F], w: Int
](
    x: SIMD[_F, w], seed: SIMD[_F, w], a: SIMD[_F, w], b: SIMD[_F, w]
) -> SIMD[_F, w]:
    return df[w](x, a, b) * seed


def _product[
    d: DType, S: AnyType, //, options: Int, df: _Formula[options]
](x: Tensor[d], seed: S, attrs: List[Float64]) raises -> Tensor[d]:
    comptime if options == 0:
        return map[_seeded[d, df, ...]](x, seed)
    elif options == 1:
        return _as[d](map[_seeded1[df, ...]](_as[_F](x), seed, attrs[0]))
    else:
        return _as[d](
            map[_seeded2[df, ...]](_as[_F](x), seed, attrs[0], attrs[1])
        )


def _backward[
    d: DType, options: Int, df: _Formula[options]
](mut tape: Tape[d], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    ref attrs = tape.nodes[i].attrs
    var uniform = tape.uniform_grad(y)
    comptime work = d if options == 0 else _F
    var dx: Tensor[d]
    if uniform:
        # Match the seed that Tape._write_out would put in a dense tensor.
        var seed = Scalar[d](uniform[]).cast[work]()
        dx = _product[options, df](tape[x], seed, attrs)
    else:
        dx = _product[options, df](tape[x], _as[work](tape.grad(y)), attrs)
    tape.accumulate(x, dx^)
