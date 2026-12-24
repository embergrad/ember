# Ember documentation

Ember is a tensor and neural network library written in Mojo. Build a model in Mojo or Python and train it on a CPU or an NVIDIA GPU.

## Get started

=== "Mojo"

    ```sh
    git clone https://github.com/embergrad/ember.git
    cd ember
    uv run mojo run -I . examples/quickstart.mojo
    ```

    [Installation requirements](getting-started/install.md) · [Mojo quickstart](getting-started/quickstart.md)

=== "Python"

    ```sh
    pip install ember-mojo
    ```

    [Use Ember with NumPy](getting-started/python.md) · [Python bindings](python-bindings.md)

## Explore Ember

<div class="routes" markdown="1">

- [Tour of Ember](manual/tour.md) From your first tensor to a trained classifier.
- [API reference](reference/index.md) Look up a signature, default or return type.
- [Training a network](guide/training.md) Follow one step through the gradient tape.
- [Optimizers](reference/optim.md) Choose an update rule and set the learning rate.
- [Benchmarks](performance/results.md) Compare training times and accuracy with PyTorch.

</div>
