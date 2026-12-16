# API reference

These pages come from the docstrings in the source. For the Mojo packages, the documentation
build runs `mojo doc` and then
[`scripts/docs/gen_api.py`](https://github.com/nico-byte/ember/blob/master/scripts/docs/gen_api.py). For the
Python package, it runs
[`scripts/docs/gen_python_api.py`](https://github.com/nico-byte/ember/blob/master/scripts/docs/gen_python_api.py).
To change a page, change the docstring.

| Package                      | Contents                                                       |
| ---------------------------- | -------------------------------------------------------------- |
| [`ember.tensor`](tensor.md)  | `Tensor`, `TensorLayout`, `Device`, `gpu_count`, `capture`, `StepGraph`, `PinnedBuffer`, `Stream`, `Event`. |
| [`ember.gpu`](gpu.md) | `autotune`, `clear_autotune`, `TuningResult`. |
| [`ember.interop`](interop.md) | `from_numpy`, `numpy_view`: tensors from NumPy arrays.        |
| [`ember.ops`](ops.md)        | `matmul`, `matmul_nt`, `matmul_tn`, the `_into` forms, `conv2d`, `max_pool2d`, `map`, `map_`, `sum`, `sum_rows`, `gather_rows`, `relu`, `sigmoid`, `tanh`, `set_float32_matmul_precision`. |
| [`ember.nn`](nn.md)          | `Linear`, `Conv2d`, `MaxPool2d`, `Flatten`, `ReLU`, `Sigmoid`, `Tanh`, `Sequential`, `Module`, `Parameter`, `ParamRef`, `cross_entropy`, `seed`. |
| [`ember.optim`](optim.md)    | `Optimizer`, `SGD`, `Adam`.                                    |
| [`ember.autograd`](autograd.md) | `Tape`, `Value` and the operations on a tape: `linear`, `conv2d`, `max_pool2d`, `relu`, `relu_`, `sigmoid`, `tanh`, `add`, `mul`, `map`, `sum`, `mean`, `reshape`, `mse`, `cross_entropy`. |
| [Python: `ember`](python.md) | Every name of the Python package `ember-mojo`, with its signature. |

The package `ember` exports the most used names. You can write
`from ember import Tensor, matmul, matmul_nt, relu, relu_backward`. Use `ember.nn` for layers and
`ember.optim` for optimizers. In Mojo and Python, `import ember.nn.functional as F`
provides `F.linear`, `F.conv2d`, `F.max_pool2d`, `F.relu`, `F.relu_`, `F.sigmoid`,
`F.tanh`, `F.cross_entropy` and `F.mse_loss`. Mojo re-exports the
[operations on a tape](autograd.md) here with `mse` named `mse_loss`.

Names that start with an underscore are internal. They are not on these pages, and they can
change at any time. The same holds for the package `ember.kernels`, which has the compute
kernels that `ember.ops` calls. [How the matmul works](../performance/matmul-design.md)
describes them.
