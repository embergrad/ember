# CPU training on Ryzen 7 9850X3D

Historical run from the [results index](../results.md).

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
  exists. See the [roadmap](../../roadmap.md).
- Ember needs less memory: 0.27 to 0.65 GB less in every model. The PyTorch runtime itself
  takes about 0.2 GB. Ember's tape frees each value and gradient after its last use, and
  `relu_` overwrites its input.
- From Python, the MNIST CNN takes 8 % longer per epoch than from Mojo in this table. Every
  operation of the model crosses from Python into the compiled Mojo extension. With Ember
  0.3.0 on 2026-12-12 the difference was larger: 3.9 s from Python against 3.1 s from Mojo.
  The cause is the cost of a parallel region when the calling thread is not a thread of the
  Mojo runtime. A large step now runs its layers and its backward pass on such a thread, and
  Python takes 3.3 to 3.5 s. See
  [the cost of a parallel region](python.md#the-cost-of-a-parallel-region).

More detail, including where the time of an SD19 step goes, is in the docs:
[MNIST](../../experiments/mnist.md) and [SD19](../../experiments/sd19.md).
