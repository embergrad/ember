# Ember examples

Run these commands from the repository root after `uv sync`.

| Example | Command |
| --- | --- |
| [Tensors, matrix products and layers](quickstart.mojo) | `make run` |
| [Training with a tape and SGD](training.mojo) | `uv run mojo run -I . examples/training.mojo` |
| [Activations with options, slices and a captured step](activations.mojo) | `uv run mojo run -I . examples/activations.mojo` |
| [The same activations from Python](activations.py) | `python examples/activations.py` with the `ember-mojo` package |
| [Losses with padding and class weights](losses.mojo) | `uv run mojo run -I . examples/losses.mojo` |
| [The same losses from Python](losses.py) | `python examples/losses.py` with the `ember-mojo` package |
| [Convolutional network](cnn.mojo) | `uv run mojo run -I . examples/cnn.mojo` |
| [GPU tensors and transfers](gpu.mojo) | `uv run mojo run -I . examples/gpu.mojo` |
| [Capturing a GPU step](training_gpu.mojo) | `uv run mojo run -I . examples/training_gpu.mojo` |
| [Resuming before and after a rate change](resume.py) | `python examples/resume.py` with the `ember-mojo` package |
| [Going back to an earlier update in memory](resume.mojo) | `uv run mojo run -I . examples/resume.mojo` |
| [Shared and detached branches in mixed precision](branches.py) | `python examples/branches.py` with the `ember-mojo` package |
| [The same gradients from Mojo](branches.mojo) | `uv run mojo run -I . examples/branches.mojo` |
| [Grouped GPU transfers](grouped_step.py) | `python examples/grouped_step.py` with the `ember-mojo` package and a GPU |
| [The same pattern in Mojo](grouped_step.mojo) | `uv run mojo run -I . examples/grouped_step.mojo` |
| [Exporting and loading ONNX models](onnx_models.py) | `python examples/onnx_models.py` with the `ember-mojo[onnx]` package |
| [Running a compiled training loop](built.mojo) | `uv run mojo run -I . examples/built.mojo` |
| [Inspecting an SD19 training graph](visualize.mojo) | `make visualize` |

Open `build/examples/tape.json` in the
[tape viewer](https://nico-byte.github.io/ember/guide/visualize/).
The [experiments](../experiments/README.md) train on real datasets.
Use the [benchmark suite](../benchmarks/README.md) for performance measurements.
