# Tour of Ember

Start with a tensor and finish with a classifier you can save and reload.
The examples use Mojo and run on a CPU. If you work in Python, follow the
[NumPy training example](../getting-started/python.md#training) instead.

[Install Ember](../getting-started/install.md) before you start, or jump straight to the chapter you need.

<div class="tour" markdown="1">

1. [Tensors](../guide/tensors.md) Create a tensor, read individual elements and reshape a view without copying its data.
2. [Matrix products](../guide/matmul.md) Multiply batches of matrices and use a transposed weight matrix without allocating a copy.
3. [Training a network](../guide/training.md) Build a two-layer classifier, record a forward pass on a tape and update the weights with SGD.
4. [Activations](../guide/activations.md) Choose an activation, set its options and apply it to a slice.
5. [Losses](../guide/losses.md) Leave padding out of a loss, weight its classes and scale the gradient of each row.
6. [Convolutional networks](../guide/cnn.md) Replace the first linear layer with filters that learn from neighboring pixels.
7. [Save and load](../guide/save-load.md) Save weights and optimizer state, then resume training from a checkpoint.
8. [Visualizing the graph](../guide/visualize.md) Inspect the operations on a tape and trace the path from inputs to loss.

</div>
