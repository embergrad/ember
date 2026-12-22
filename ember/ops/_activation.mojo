"""Apply Float32 activation formulas to Float32 or BFloat16 tensors."""

from ember.ops.map import Formula1, Formula2, Formula3, map
from ember.tensor import Tensor

comptime _F = DType.float32
comptime _Formula[options: Int] = (
    Formula1[_F] if options == 0 else Formula2[_F] if options == 1 else Formula3[_F]
)


def _check_activation_dtype[d: DType](name: String) raises:
    comptime if d != _F and d != DType.bfloat16:
        raise Error(name, ": expected float32 or bfloat16")


def _as[src: DType, //, dst: DType](x: Tensor[src]) raises -> Tensor[dst]:
    comptime if src == dst:
        return rebind[Tensor[dst]](x).view()
    else:
        return x.cast[dst]()


def _unary[d: DType, f: Formula1[_F], w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    return f[w](x.cast[_F]()).cast[d]()


def _activation[
    d: DType, //, options: Int, f: _Formula[options]
](x: Tensor[d], attrs: List[Float64] = []) raises -> Tensor[d]:
    # map converts scalars to the tensor dtype. Widen the tensor only when
    # there are runtime options; otherwise widen lanes inside the map.
    comptime if options == 0:
        return map[_unary[d, f, ...]](x)
    elif options == 1:
        return _as[d](map[f](_as[_F](x), attrs[0]))
    else:
        return _as[d](map[f](_as[_F](x), attrs[0], attrs[1]))
