# MNIST

> **Historical measurements.** Timings on this page apply to the experiments described here.
> See [versioned training results](../performance/results.md) for comparisons by GPU and build.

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

## Results

On a Ryzen 7 9850X3D:

| Library | Test accuracy, 5 epochs | Test accuracy, 20 epochs | Time per epoch | Memory  |
| ------- | ----------------------: | -----------------------: | -------------: | ------: |
| Ember   |                 ~97.5 % |                    ~98 % |         0.14 s | 0.11 GB |
| PyTorch |                 ~97.5 % |                    ~98 % |         0.20 s | 0.38 GB |

Both trainers keep the images as bytes and convert each batch, as in the
[SD19 experiment](sd19.md). Memory is the peak resident memory of the process.

The matrices of this model are small, for example 64 x 784 x 128. At this size, the cost to
start threads is a large part of each product, so the speed of the kernel has little effect.
The [SD19 experiment](sd19.md) uses the same task with much larger matrices.
