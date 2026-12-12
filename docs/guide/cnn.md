# A convolutional network

`Conv2d`, `MaxPool2d` and `Flatten` are the layers for images. This page shows their shape
rules, two ways to write a model, and a training step. [Training a network](training.md)
explains the tape and the optimizer.

The complete code of this page is in
[`docs/snippets/cnn.mojo`](https://github.com/nico-byte/ember/blob/master/docs/snippets/cnn.mojo).

## Images and shapes

A batch of images is a tensor of shape `[batch, channels, height, width]`, as in PyTorch.

```mojo
--8<-- "docs/snippets/cnn.mojo:shapes"
```

- `Conv2d[F32](in_channels, out_channels, kernel)` has a square kernel. `stride` is 1 and
  `padding` is 0 unless you give them. `bias=False` removes the bias.
- The weight has the shape `[out_channels, in_channels, kernel, kernel]` and the bias
  `[out_channels]`. A new layer has He-uniform weights and a zero bias.
- The output height is `(height + 2 * padding - kernel) // stride + 1`. The width follows the
  same rule. A 3 x 3 kernel with `padding=1` keeps the size of the image.
- `MaxPool2d[F32](kernel)` takes the maximum of each square window. Its stride is the kernel
  size unless you give one, and it has no padding. The output height is
  `(height - kernel) // stride + 1`.
- The layers raise an error when the shapes do not fit. The input must be contiguous.

`conv.forward(x)` applies a layer without a tape. `conv(tape, x)` records it on a tape.

## Functions without a layer

`conv2d` and `max_pool2d` of `ember.ops` take tensors. Use them when you have your own weight:

```mojo
--8<-- "docs/snippets/cnn.mojo:ops"
```

A third argument of `conv2d` is the bias. The functions of the same names in `ember.autograd`
take a tape and values.

## A model as a `Sequential`

```mojo
--8<-- "docs/snippets/cnn.mojo:sequential"
```

Each pooling layer halves the image: 28, then 14, then 7. Thus the first linear layer gets
64 x 7 x 7 = 3136 inputs. `Flatten` changes `[batch, 64, 7, 7]` into `[batch, 3136]` without a
copy.

`ReLU[F32](inplace=True)` overwrites its input on a tape. A convolution and its ReLU then hold
one tensor, not two. A `Sequential` has `forward(x)`, a call with a tape and `parameters()`, as
each layer has.

## A model as a struct

A struct with the `Module` trait lets you write the forward pass yourself:

```mojo
--8<-- "docs/snippets/cnn.mojo:model"
```

`ag.relu_` is the in-place ReLU, and `ag.reshape` does the work of `Flatten`. `ag.relu_`
raises an error if a write to its input would change a value that the backward pass reads.
Examples are an input of the tape and a parameter.
[Freeing during the backward pass](../autograd/design.md#freeing-during-the-backward-pass)
gives all cases.

## Train

The step is the same as for an MLP. The example uses 16 random images:

```mojo
--8<-- "docs/snippets/cnn.mojo:train"
```

`tape.summary()` prints the recorded step, and the loss falls:

```text
#   op             inputs                        output               keeps
0   conv2d         %0, conv1.weight, conv1.bias  %3 [16, 32, 28, 28]  %0, conv1.weight
1   relu_          %3                            %4 [16, 32, 28, 28]  %4
2   max_pool2d     %4                            %5 [16, 32, 14, 14]  %4
3   conv2d         %5, conv2.weight, conv2.bias  %8 [16, 64, 14, 14]  %5, conv2.weight
4   relu_          %8                            %9 [16, 64, 14, 14]  %9
5   max_pool2d     %9                            %10 [16, 64, 7, 7]   %9
6   reshape        %10                           %11 [16, 3136]
7   linear         %11, fc1.weight, fc1.bias     %14 [16, 128]        %11, fc1.weight
8   relu_          %14                           %15 [16, 128]        %15
9   linear         %15, fc2.weight, fc2.bias     %18 [16, 10]         %15, fc2.weight
10  cross_entropy  %18                           %20 []               d_cross_entropy
parameters 421,642 | kept 3.1 MB | grads 0.0 MB

loss 4.1319943 peak MB 3
loss 3.6500847 peak MB 3
loss 3.5208573 peak MB 3
loss 2.799166 peak MB 3
loss 2.4449215 peak MB 3
```

The activations of the convolutions use most of the memory of a step. `tape.peak_bytes()`
gives the largest number of bytes that the tape held at one time. The backward pass frees
each value and each gradient after its last use, so the peak is less than their sum.
[Showing the graph](visualize.md) explains the summary.

## Evaluate without a tape

For evaluation, call `forward` of each layer. No tape records the operations, and no value
stays in memory for a backward pass:

```mojo
--8<-- "docs/snippets/cnn.mojo:predict"
```

`relu_` of `ember` overwrites a tensor in place. `view` changes the shape without a copy.

## On the GPU

Give `device=Device.gpu()` to `Conv2d` and `Linear`, and move each batch to the GPU. The rest
of the code stays the same. [The GPU](gpu.md) shows devices, and
[Training a network](training.md#on-the-gpu) shows a training step on the GPU.

After `set_float32_matmul_precision("high")`, the forward pass of a convolution with at least
256 inputs per output runs on the tensor cores in TF32.
[Convolution on the GPU](../performance/gpu-conv.md) describes the kernels.

## The complete example

[`experiments/mnist/train_cnn.mojo`](https://github.com/nico-byte/ember/blob/master/experiments/mnist/train_cnn.mojo)
trains this model on MNIST. It gets 98.7 % test accuracy after three epochs:

```sh
make mnist-data
uv run mojo run -I . experiments/mnist/train_cnn.mojo
```

`-D PROFILE=1` prints the memory of one step.
[`experiments/sd19/train_cnn.mojo`](https://github.com/nico-byte/ember/blob/master/experiments/sd19/train_cnn.mojo)
trains a CNN with three convolutions on 128 x 128 images. The
[experiments table](https://github.com/nico-byte/ember/blob/master/experiments/README.md#results)
gives the times and the memory against PyTorch.

## Limits

- On the CPU, only stride-1 convolutions that keep the image size use the fast im2col.
- `Conv2d` has no dilation and no groups. `MaxPool2d` has no padding.
- Ember has no batch normalization, dropout, average pooling or `Conv1d` yet. The
  [roadmap](../roadmap.md#07-layers-for-convolutional-networks) plans them.
