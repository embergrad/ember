# Experiments

[GPU tuning](../docs/performance/gpu-tuning.md) compares kernel choices on one
NVIDIA device. Use it to measure a GPU and contribute settings.

## Training comparisons

Each training experiment trains the same model, on the same data, with the same optimizer, in Ember and
in PyTorch. The two results show whether Ember learns correctly (the accuracy should
match) and how fast it is and how much memory it needs.

| Experiment | Task | Models |
| ---------- | ---- | ------ |
| [`mnist/`](mnist) | Handwritten digits, 28 x 28 pixels, 60,000 training and 10,000 test images | An MLP and a CNN |
| [`sd19/`](sd19) | The same task at 128 x 128 pixels: digits from [NIST Special Database 19](https://www.nist.gov/srd/nist-special-database-19), with no writer in both sets | An MLP and a CNN |

[`fused/`](fused) is not a training run. It times long elementwise formulas (activations,
loss terms, a normalization, an AdamW step) as tensor operators and as one `map` call, in
Ember and in PyTorch. See [Fused formulas](#fused-formulas) below.

SD19 is there because MNIST's matrices are small. At 28 x 28, starting threads costs about as
much as the arithmetic. At 128 x 128, the matmul and convolution kernels do the work.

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

Ember 0.2.1 and PyTorch 2.15 (CPU, 8 threads) on a Ryzen 7 9850X3D (8 cores) under WSL2,
measured on 2026-12-10. The time is per epoch after the first. The first epoch also reads the
memory-mapped images from disk. Memory is the peak resident memory of the process, sampled
every 0.2 s. It includes the pages of the images.

| Model | Library | Test accuracy | Time per epoch | Memory |
| ----- | ------- | ------------: | -------------: | -----: |
| MNIST MLP | Ember | 97.4 % | 0.14 s | 0.11 GB |
| | PyTorch | 97.5 % | 0.20 s | 0.38 GB |
| MNIST CNN | Ember (Mojo) | 98.7 % | 3.56 s | 0.22 GB |
| | Ember (Python) | 98.7 % | 3.84 s | |
| | PyTorch | 98.7 % | 3.21 s | 0.52 GB |
| SD19 MLP | Ember | 91.7 % | 4.1 s | 1.37 GB |
| | PyTorch | 91.3 % | 13.4 s | 1.67 GB |
| SD19 CNN | Ember | 93.0 % | 40.2 s | 1.56 GB |
| | PyTorch | 93.9 % | 131.6 s | 2.21 GB |

What the numbers show:

- The accuracy matches. The MLPs end within 0.4 points of PyTorch. Started from the same
  weights on the same batches, the SD19 CNN gives the same loss as PyTorch to four digits.
  Its 0.9-point gap after two epochs comes from the different random initial weights. At
  this learning rate the first steps spike (a loss of 40 at step 2), and the size of the
  spikes depends on the draw. This is also why Ember's first-epoch loss is higher
  (0.49 against 0.33).
- Ember is faster where the matrices are large. The SD19 models train 3.3 times faster.
  The kernels are a cache-tuned GEMM and a convolution that splits the batch, and each image,
  across cores.
- PyTorch is faster on the MNIST CNN by 11 %. Its layers are small, so most of the gap is
  the cost of starting parallel work: Mojo's `parallelize` takes 5 to 30 µs per region. A
  thread pool would fix this, but Mojo 1.2 cannot call a closure from a thread that already
  exists. See the [roadmap](../docs/roadmap.md).
- Ember needs less memory: 0.27 to 0.65 GB less in every model. The PyTorch runtime itself
  takes about 0.2 GB. Ember's tape frees each value and gradient after its last use, and
  `relu_` overwrites its input.
- From Python, the MNIST CNN takes 8 % longer per epoch than from Mojo in this table. Every
  operation of the model crosses from Python into the compiled Mojo extension. With Ember
  0.3.0 on 2026-12-12 the difference was larger: 3.9 s from Python against 3.1 s from Mojo.
  The cause is the cost of a parallel region when the calling thread is not a thread of the
  Mojo runtime. A large step now runs its layers and its backward pass on such a thread, and
  Python takes 3.3 to 3.5 s. See
  [the cost of a parallel region](../docs/getting-started/python.md#the-cost-of-a-parallel-region).

More detail, including where the time of an SD19 step goes, is in the docs:
[MNIST](../docs/experiments/mnist.md) and [SD19](../docs/experiments/sd19.md).

## Fused formulas

```sh
make fused                                             # all sizes, CPU and GPU
uv run mojo run -I . -D N=1048576 experiments/fused/fused.mojo
uv run python experiments/fused/fused_torch.py          # or with the element count
uv run python experiments/fused/fused_compile.py        # needs the installed package
```

A formula written with tensor operators runs one loop and writes one temporary tensor for
each operator. `map` compiles the formula into one loop, or one GPU kernel, and takes up to
eight tensors and run-time scalars. From Python, `ember.compile` turns a function of NumPy
operations into such a formula, with its derivative: `fused_compile.py` times four of them
against NumPy.

The tables for the CPU and the GPU, against PyTorch and `torch.compile`, and the accuracy are
in [the docs](../docs/experiments/fused.md).
