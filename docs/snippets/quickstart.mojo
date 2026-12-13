from ember import Tensor, matmul, matmul_nt, relu
from ember.kernels.cpu import activation
from ember.nn import Linear
from ember.ops import map, map_

comptime F32 = DType.float32


# --8<-- [start:formula]
def gelu[w: Int](x: SIMD[F32, w]) -> SIMD[F32, w]:
    """GELU in its tanh form, for vectors of any width."""
    var inner = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1 + activation.tanh(inner))


def weighted[
    w: Int
](a: SIMD[F32, w], b: SIMD[F32, w], c: SIMD[F32, w]) -> SIMD[F32, w]:
    """Pick a where c is positive, b elsewhere."""
    return c.gt(0).select(a, b)


def step[
    w: Int
](p: SIMD[F32, w], g: SIMD[F32, w], lr: SIMD[F32, w]) -> SIMD[F32, w]:
    """One SGD step. The scalar lr arrives in every lane of a vector."""
    return p - lr * g


# --8<-- [end:formula]
# --8<-- [start:formula2]
def momentum_step[
    w: Int
](
    p: SIMD[F32, w],
    velocity: SIMD[F32, w],
    g: SIMD[F32, w],
    lr: SIMD[F32, w],
    momentum: SIMD[F32, w],
) -> Tuple[SIMD[F32, w], SIMD[F32, w]]:
    """SGD with momentum: the new parameter and the new velocity."""
    var v2 = momentum * velocity + g
    return (p - lr * v2, v2)


# --8<-- [end:formula2]


def main() raises:
    # --8<-- [start:tensors]
    var a = Tensor[F32](64, 128)  # zero-initialized, shape [64, 128]
    var b = Tensor[F32](128, 32)
    a.rand()  # uniform in [0, 1)
    b.rand()
    a[0, 0] = 1.5  # write one element
    print(a.shape(), a.rank(), a[0, 0])
    # --8<-- [end:tensors]

    # --8<-- [start:matmul]
    var c = matmul(a, b)  # [64, 128] @ [128, 32] -> [64, 32]
    var w = Tensor[F32](10, 128)  # stored as [out, in], like torch
    w.rand()
    var d = matmul_nt(a, w)  # a @ w.T -> [64, 10], without a copy of w.T
    print(c.shape(), d.shape())
    # --8<-- [end:matmul]

    # --8<-- [start:map]
    var g = map[gelu](a)  # one pass over a, no temporary tensors
    var picked = map[weighted](a, g, a)  # tensors of one shape
    var lr: Float32 = 0.1  # only known at run time: passed as a scalar
    var stepped = map[step](a, g, lr)
    map_[gelu](g)  # in place: g = gelu(g)
    print(g.shape(), picked.shape(), stepped.shape())
    # --8<-- [end:map]

    # --8<-- [start:map2]
    var velocity = Tensor[F32](64, 128)
    # One pass writes both tensors: stepped and velocity.
    map_[momentum_step](stepped, velocity, g, lr, 0.9)
    print(stepped[0, 0], velocity[0, 0])
    # --8<-- [end:map2]

    # --8<-- [start:map2new]
    # The same formula with `map`: two new tensors, and no value changes.
    var both = map[momentum_step](stepped, velocity, g, lr, 0.9)
    print(both[0][0, 0], both[1][0, 0])
    # --8<-- [end:map2new]

    # --8<-- [start:layer]
    var layer = Linear[F32](128, 10)
    var y = relu(layer.forward(a))  # [64, 10]
    print(layer, "->", y.shape())
    # --8<-- [end:layer]
