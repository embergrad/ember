# Roadmap

This page gives the [road to version 1.0](#road-to-10), what is [not planned](#not-planned)
and the [known limits](#known-limits). [History](history.md) lists the finished work and what
it showed: autograd, convolutions, CPU scaling and the GPU backend.

## Road to 1.0

Version 1.0 promises three things:

- Five reference models train on the CPU and on the GPU within 5 % of PyTorch's time,
  with less memory. They are the MLP and the CNN of the experiments, which do today, a
  ResNet-style network, an LSTM and a small transformer language model.
- No silent errors. A wrong shape, device or type raises an error. No operation reads
  past a buffer or stops the process.
- A stable API in Mojo and in Python, with semantic versioning from then on.

The lists come from a comparison with the public API of PyTorch 2.9. It has 162 layer
classes, 15 optimizers, 15 learning-rate schedules and about 600 tensor methods. Ember has
11, 2, 0 and about 30. Version 1.0 needs about 45, 5, 6 and 60 of them. Every new operation
runs on the CPU and the GPU, has a gradient test and gets a Python binding.

| Version | Theme | Trains |
| ------- | ----- | ------ |
| 0.4 | A safe core | |
| 0.5 | Shapes and axes | |
| 0.6 | Optimizers and losses | |
| 0.7 | Layers for convolutional networks | A ResNet-style network |
| 0.8 | Recurrent layers | An LSTM |
| 0.9 | The transformer | A small language model |
| 0.10 | Hardware and what surrounds training | All five, on more hardware |
| 1.0 | The API is frozen | |

### 0.4: a safe core

- Elementwise operations check shapes and broadcast. Today `a + b` with two sizes reads
  past the smaller tensor.
- Every operation that a device does not support raises an error. Today some stop the
  process.
- `copy()`, `reshape()` and the elementwise operations work on strided views.
- A value on the tape has `-`, `/`, negation, powers and operations with a number. Today
  it has `+` and `*`.
- The elementwise functions as methods: `exp`, `log`, `sqrt`, `abs`, `clamp`, `where` and
  the comparisons. Each is a `map` formula.
- Creation functions: `ones`, `full`, `arange`, `rand`, `randn`, `zeros_like`.

### 0.5: shapes and axes

Normalization layers, recurrent layers and attention all need these.

- With a gradient: indexing and slicing, `cat`, `stack`, `split`, `transpose` and
  `permute`, `squeeze` and `unsqueeze`, `expand`.
- Reductions along an axis, with `keepdim`: `sum`, `mean`, `max`, `min`, `var`, `std`,
  `argmax`. Today `sum` and `mean` reduce the whole tensor.
- Masks and lookups: `masked_fill`, `tril` and `triu`, `gather`, `index_select`,
  `one_hot`, `topk`, `sort`.
- Control of the gradient: `detach`, parameters that are frozen, a mode that records
  nothing.
- Boolean masks, int64 labels and casts between the types.

### 0.6: optimizers and losses

An optimizer that a user writes as formulas is as fast as a built-in one.

- `map` writes several tensors from one loop or kernel, first in Mojo, then as a function
  of `ember.compile` that returns several results. An AdamW step as three `map_` calls
  takes 1.75 ms for 16.8 million parameters on the GPU. One kernel in PyTorch takes
  1.28 ms.
- `SGD` with momentum and weight decay, `AdamW`, `RMSprop`, `Adagrad`.
- Groups of parameters with their own learning rate, and gradient clipping by norm and
  by value.
- The state of an optimizer can be saved.
- Schedules: step, cosine, linear warm-up, one cycle, reduce on plateau, and a function
  of the user. The learning rate becomes an input of a captured step, which fixes it
  today.
- Losses: options for cross-entropy (label smoothing, ignored labels, class weights, no
  reduction), `NLLLoss`, binary cross-entropy with logits, L1, Huber, KL divergence.
- Activations: GELU, SiLU, LeakyReLU, ELU, Softplus. Each is a `map` formula.

### 0.7: layers for convolutional networks

- `BatchNorm1d`, `BatchNorm2d`, `GroupNorm` and `Dropout`, with `train()` and `eval()`.
- `Module`: buffers, for the running statistics, named parameters, moving a model to a
  device, `ModuleList`, `ModuleDict`, `Identity`.
- `AvgPool2d`, `AdaptiveAvgPool2d`, `MaxPool1d`.
- `Conv2d` with dilation and groups, and a fast path for strided convolutions.
- `Conv1d`, `ConvTranspose2d`, `Upsample` (nearest and bilinear) and padding.

### 0.8: recurrent layers

- `nn.Embedding`: a lookup of rows by token id, whose gradient adds each output row into
  the row it came from. `gather_rows` is the forward pass on the CPU.
- `nn.RNN`, `nn.LSTM`, `nn.GRU` and their cells. The cell h = tanh(W x + U h + b) is
  `linear`, `add` and `tanh`. A parameter that is used at every time step already gets
  its gradients added up. The layer unrolls the cell over the time steps. The slice and
  the concatenation of 0.5 take one step out of the input and join the hidden states.
- The update of an LSTM cell is one formula with two results, c and h: one kernel with
  the `map` of 0.6.
- On the GPU, a captured step removes the launch cost of the unrolled steps when the
  sequence length is fixed.

### 0.9: the transformer

- A matrix product of two values of the tape, batched over the heads, with both
  gradients. `linear` multiplies a value by a weight only.
- `softmax` and `log_softmax` along an axis, with an optional mask for causal attention,
  as one kernel for each pass.
- `LayerNorm` as a kernel for each pass: the mean and the variance of each row.
- `nn.MultiheadAttention`, `nn.TransformerEncoderLayer` and `nn.TransformerDecoderLayer`.

### 0.10: hardware and what surrounds training

- The RTX 5060 Ti is the first [measured device profile](performance/gpu-tuning.md).
  Validate a second NVIDIA generation and data center GPUs, including memory limits,
  numerical accuracy and training throughput. Evaluate AMD and Apple silicon separately
  where the backend or instruction set needs different kernels.
- A file format for the state of a model and of an optimizer.
- A batch iterator over arrays: shuffled, with or without the last partial batch, copied
  to the GPU.
- The number of CPU threads as a setting, and the GPU memory in use as a number.
- A public gradient check.
- A benchmark suite that fails when a kernel gets slower, and the matrix products that
  are still more than 5 % behind cuBLAS.

Nice to have, and no condition for 1.0:

- **ONNX export.** One forward pass on the tape is the graph: an exporter writes each
  recorded operation as an ONNX node, with the parameters as initializers. A node of the
  tape already holds the name of its operation, its inputs and its attributes. Thus the
  exporter is a table from those names to ONNX operators. A formula of `ember.compile` is
  an expression tree and exports as elementwise nodes. A Mojo `map` formula is compiled
  code and cannot be exported.
- **Export of a recorded graph** with its weights in Ember's own format, to run a model
  without the code that built it.

### 1.0: the API is frozen

- A review of the names in Mojo and Python, and the last renames.
- No "planned" entry is left in the [Python bindings](python-bindings.md).
- The reference documentation is complete.
- A statement of which Mojo versions a release supports. Ember is compiled on the user's
  machine, so a Mojo release can break it.

Not in 1.0:

- CTC loss, the margin and ranking losses, LBFGS and 3D convolutions.
- Worker processes for data loading, and more than one GPU.
- `einsum`, and the `linalg`, `fft`, `special`, `distributions`, sparse, complex and
  quantization parts of PyTorch.
- Hooks. They come later, as an optional callback for each node of the tape.

The CPU thread pool needs a Mojo version after 1.2 and does not hold 1.0 back.

## Not planned

- Higher-order derivatives.
- In-place changes to recorded values. This is a rule. There is no version counter. `relu_`
  refuses a value that a backward function reads.
- A fused SGD update in the weight-gradient GEMM. It is faster, but only for plain SGD, and it
  goes around the `Optimizer` interface. All optimizers get the gradient.
- Buffer reuse across steps: the allocator already does it. See the
  [history](history.md#convolutions-and-memory).

## Known limits

- Elementwise operators do not broadcast and do not check shapes.
- `copy()`, `reshape()` and the elementwise operators do not support strided views.
- Only stride-1 convolutions that keep the image size use the fast im2col.
- On the GPU, the elementwise operations, `sum`, `sum_rows`, max pooling, `matmul`,
  `conv2d`, every operation of the tape, `cross_entropy`, SGD and Adam run. The others, such
  as `gather_rows`, stop the process with a message. Only float types were tested. The
  fast matrix and convolution kernels need 4-byte elements (float32): other types use the
  slower kernel that stages tiles in registers.
- A captured step fixes what its host code decided at the capture: the shapes, the learning
  rate, and which parameters get a gradient. A different batch size needs its own capture.
- On the GPU, a float32 product on 128 x 128 tiles (1024 x 1024 and larger) is one sum per
  thread over all of K. 1024 x 1024 x 1024 of equal elements is off by 1.1e-5, 3 times
  cuBLAS's error. Smaller products with a long K run in
  [slices](performance/gpu-matmul.md#ordered-slices).
- A formula with one result takes at most eight values. A formula with two to four results
  takes up to 12 values, in Mojo only. On the tape `map` takes one to
  three inputs in Mojo, and up to seven
  arrays and numbers through `ember.compile` in Python.
- From Python and in a program made with `mojo build`, a parallel region on the CPU costs
  12 to 26 µs and not 2 to 5 µs. From Python, the backward pass and the layers of a
  `Sequential` do not have this cost in a large step. A model with its own `forward`, the
  optimizer and the loss have it. See
  [the cost of a parallel region](getting-started/python.md#the-cost-of-a-parallel-region).
- In a captured step, the scalars of a formula keep the values of the capture. An optimizer
  that a user writes as a formula cannot change a scalar from step to step there.
- A formula of `ember.compile` has one output, does not broadcast and contains no
  reduction. Each formula compiles for about 5 s at its first call on a machine.
- A formula computes the gradient for a parameter into a new tensor and copies it into
  the parameter's buffer. That is one pass more than for another value. The layers write
  theirs in place.
- A loop of fewer than 262,144 elements runs on one thread, whatever the formula costs.
  The focal loss terms take 44 µs for 65,536 elements, against 23 µs under
  `torch.compile`.
