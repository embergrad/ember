# Experiments

See [benchmarks](../benchmarks/README.md) for the GPU suite and diagnostics.

## Training comparisons

Each training experiment trains the same model, on the same data, with the same optimizer, in Ember and
in PyTorch. The two results show whether Ember learns correctly (the accuracy should
match) and how fast it is and how much memory it needs.

| Experiment | Task | Models |
| ---------- | ---- | ------ |
| [`mnist/`](mnist) | Handwritten digits, 28 x 28 pixels, 60,000 training and 10,000 test images | An MLP and a CNN |
| [`sd19/`](sd19) | The same task at 128 x 128 pixels: digits from [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19), with no writer in both sets | An MLP and a CNN |

## Files

| File | What it does |
| ---- | ------------ |
| `download.py` | Downloads the data into `data/<experiment>/` as `uint8` NumPy arrays. SD19 downloads `by_class.zip` (about 1 GB), checks its MD5 sum and inverts the images (bright digits on black, as in MNIST). Then it samples 60,000 training and 10,000 test digits with seed 42. |
| `train.mojo` | The MLP, in Mojo with Ember. |
| `train_cnn.mojo` | The CNN, in Mojo with Ember. |
| `train_torch.py`, `train_cnn_torch.py` | The same models in PyTorch. |
| `mnist/train_cnn.py` | The MNIST CNN in Python with the `ember-mojo` package. This is the Python training API, with the same model and SGD as `train_cnn.mojo`. |
| `fused/fused.mojo` | Nine formulas as operators and as `map` calls, on the CPU and the GPU, each checked against float64. |
| `fused/fused_torch.py` | The same formulas in PyTorch: as operators, as the built-in function, and through `torch.compile`. |
| `fused/fused_compile.py` | Four of them from Python: as NumPy operations and through `ember.compile`. Needs the installed package. |

All trainers:

- keep the images as bytes and convert and normalize each batch, so the SD19 training set
  needs 1 GB instead of 3.9 GB as float32,
- memory-map the image files (`mmap_mode="r"`), so the system can reclaim their pages and a
  dataset larger than the RAM still trains,
- use plain SGD, seed 42, and print the mean loss, the test accuracy and the time of each
  epoch.

## Run

```sh
make mnist-data                    # about 11 MB
make sd19-data                     # about 1 GB download

uv run mojo run -I . experiments/mnist/train.mojo
uv run mojo run -I . experiments/mnist/train_cnn.mojo
uv run mojo run -I . experiments/sd19/train.mojo
uv run mojo run -I . experiments/sd19/train_cnn.mojo

uv run python experiments/mnist/train_torch.py       # and the other *_torch.py files

pip install ember-mojo
python experiments/mnist/train_cnn.py
```

The Mojo trainers take `-D EPOCHS=n`, and all but the MNIST MLP take `-D BATCH=n`. The CNN
trainers take `-D PROFILE=1` to print the memory of one step, and `sd19/train.mojo` takes
`-D HIDDEN=n`. The PyTorch
scripts take the epoch count as their first argument.

## Models

| Model | Layers | Batch | Learning rate | Epochs |
| ----- | ------ | ----: | ------------: | -----: |
| MNIST MLP | 784-128-10, ReLU | 64 | 0.1 | 5 |
| MNIST CNN | conv 3x3 1→32, ReLU, pool 2, then conv 3x3 32→64, ReLU, pool 2, then 3136-128-10 | 64 | 0.05 | 3 |
| SD19 MLP | 16384-1024-10, ReLU | 128 | 0.01 | 5 |
| SD19 CNN | conv 3x3 1→16, 16→32, 32→64, each with ReLU and pool 2, then 16384-128-10 | 128 | 0.02 | 2 |

Both libraries use He-uniform weights for the convolutions, Xavier-uniform weights for the
linear layers, and zero biases.

## Results

The [results index](../docs/performance/results.md) lists versioned GPU runs.
Follow the [publication instructions](../docs/performance/gpu-playbook.md#publishing-results)
to add a report.
