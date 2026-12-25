"""Compare Ember tensors with NumPy arrays and torch tensors."""

from std.memory import unsafe_memcpy
from std.python import Python, PythonObject

from ember import Tensor
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def to_numpy(t: Tensor[F32]) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var shape = Python.list()
    for dim in t.layout.shape:
        shape.append(dim)
    var out = np.zeros(shape, dtype=np.float32)
    unsafe_memcpy(
        dest=out.ctypes.data.unsafe_get_as_pointer[F32](),
        src=t.unsafe_ptr(),
        count=t.size,
    )
    return out


def check_tensor(
    mut results: TensorTestResults,
    name: String,
    got: Tensor[F32],
    want: PythonObject,
    atol: Float64 = 1e-5,
) raises:
    """Compare a tensor with a torch tensor (or numpy array) element-wise.

    A long float32 sum can differ from torch's by more than the default
    `atol` where its terms nearly cancel; such tests pass a larger one.
    """
    var to_np = Python.evaluate(
        "lambda t: t.detach().numpy() if hasattr(t, 'detach')"
        " else __import__('numpy').asarray(t)"
    )
    var want_np = to_np(want)
    var flat = want_np.flatten()
    if got.size != Int(py=flat.size):
        # The loop below compares only the elements of `got`.
        results.assert_close(
            Float64(got.size),
            Float64(py=flat.size),
            name + " size",
            rtol=0,
            atol=0,
        )
        return
    var bad = 0
    for i in range(got.size):
        var w = Float64(py=flat[i])
        var g = Float64(got.load(i))
        if abs(g - w) > atol + 1e-4 * abs(w):
            bad += 1
            if bad <= 3:
                results.assert_close(g, w, name + " [" + String(i) + "]")
    if bad == 0:
        results.assert_close(0, 0, name)
        print("✓", name)
