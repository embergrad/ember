# MNIST

[`experiments/mnist/train.mojo`](https://github.com/nico-byte/ember/blob/master/experiments/mnist/train.mojo)
trains a 784-128-10 multilayer perceptron (Linear, ReLU, Linear) on MNIST with SGD.

| Setting       | Value                          |
| ------------- | ------------------------------ |
| Model         | 784-128-10, ReLU               |
| Batch size    | 64                             |
| Learning rate | 0.1, plain SGD                 |
| Input scaling | (x / 255 - 0.1307) / 0.3081    |
| Seed          | 42                             |

## Run

```sh
make mnist-data   # download MNIST (about 11 MB) into data/mnist/
make mnist        # train for 5 epochs
uv run mojo run -I . -D EPOCHS=20 experiments/mnist/train.mojo
```

Each epoch prints the mean loss, the test accuracy and the time.

See the [GPU playbook](../performance/gpu-playbook.md) for the measurement protocol and the [results index](../performance/results.md) for versioned reports.
