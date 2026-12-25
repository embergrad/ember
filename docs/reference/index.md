# API reference

Choose a Mojo package below or browse the [Python API by namespace](python.md).
When both languages expose a symbol, select **Mojo** or **Python** on its page.
For example, compare the two signatures for [Adam](optim/adam.md).

| Package                      | Contents                                                       |
| ---------------------------- | -------------------------------------------------------------- |
| [`ember.tensor`](tensor.md)  | `Tensor`, `TensorLayout`, `Device`, `gpu_count`, `capture`, `StepGraph`, `PinnedBuffer`, `Stream`, `Event`. |
| [`ember.gpu`](gpu.md) | `autotune`, `clear_autotune`, `TuningResult`. |
| [`ember.interop`](interop.md) | `from_numpy`, `numpy_view`: tensors from NumPy arrays.        |
| [`ember.ops`](ops.md)        | `matmul`, `matmul_nt`, `matmul_tn`, the `_into` forms, `conv2d`, `max_pool2d`, `map`, `map_`, `sum`, `sum_rows`, `gather_rows`, `relu`, `gelu`, `silu`, `leaky_relu`, `elu`, `softplus`, `sigmoid`, `tanh`, `set_float32_matmul_precision`. |
| [`ember.nn`](nn.md)          | `Linear`, `Conv2d`, `MaxPool2d`, `Flatten`, `ReLU`, `GELU`, `SiLU`, `LeakyReLU`, `ELU`, `Softplus`, `Sigmoid`, `Tanh`, `Sequential`, `Module`, `Parameter`, `ParamRef`, `cross_entropy`, `CrossEntropyLoss`, `NLLLoss`, `MSELoss`, `BCEWithLogitsLoss`, `L1Loss`, `HuberLoss`, `KLDivLoss`, `seed`. |
| [`ember.optim`](optim.md)    | Optimizers, parameter groups and saved state. |
| [`ember.autograd`](autograd.md) | `Tape`, `Value` and the operations on a tape: `linear`, `conv2d`, `max_pool2d`, `relu`, `relu_`, `gelu`, `silu`, `leaky_relu`, `elu`, `softplus`, `sigmoid`, `tanh`, `add`, `mul`, `map`, `sum`, `mean`, `reshape`, `mse`, `cross_entropy`, `nll_loss`, `binary_cross_entropy_with_logits`, `l1_loss`, `huber_loss`, `kl_div`. |
| [Python: `ember`](python.md) | Every name of the Python package `ember-mojo`, with its signature. |

From Python, [`ember.data`](../guide/grouped.md) groups or [overlaps](../guide/pipeline.md) GPU
transfers, [`ember.checkpoint`](../guide/save-load.md#resume-python-training) saves training
state and [`ember.onnx`](../guide/onnx.md) exchanges models with other tools. They have no Mojo
counterpart.

The package `ember` exports the most used names. You can write
`from ember import Tensor, matmul, matmul_nt, relu, relu_backward`. Use `ember.nn` for layers and
`ember.optim` for optimizers. In Mojo and Python, `import ember.nn.functional as F`
provides `F.linear`, `F.conv2d`, `F.max_pool2d`, `F.relu`, `F.relu_`, `F.gelu`, `F.silu`, `F.leaky_relu`, `F.elu`, `F.softplus`, `F.sigmoid`,
`F.tanh`, `F.cross_entropy`, `F.nll_loss`,
`F.binary_cross_entropy_with_logits`, `F.l1_loss`, `F.huber_loss`, `F.kl_div` and `F.mse_loss`. Mojo re-exports the
[operations on a tape](autograd.md) here with `mse` named `mse_loss`.

Names that start with an underscore are internal. They are not on these pages, and they can
change at any time. The same holds for the package `ember.kernels`, which has the compute
kernels that `ember.ops` calls. [How the matmul works](../performance/matmul-design.md)
describes them.
