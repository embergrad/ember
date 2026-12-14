# Save and load a model

From Python, a model gives its parameters as NumPy arrays and takes them back. NumPy writes
the file. Ember has no file format of its own, and the Mojo library has no function to save a
model yet.

## Save

```python
import numpy as np
import ember

def build(device="cpu"):
    return ember.nn.Sequential(
        ember.nn.Conv2d(1, 8, 3, padding=1, device=device),
        ember.nn.ReLU(),
        ember.nn.MaxPool2d(2),
        ember.nn.Flatten(),
        ember.nn.Linear(8 * 14 * 14, 10, device=device),
    )

model = build()
# ... train the model ...
np.savez("model.npz", **model.state_dict())
```

`state_dict()` returns a dictionary with a float32 copy of each parameter. A change of an
array in the dictionary does not change the model. For the model above:

```python
{k: v.shape for k, v in model.state_dict().items()}
# {'p0': (8, 1, 3, 3), 'p1': (8,), 'p2': (10, 1568), 'p3': (1, 10)}
```

The keys are positions, not names: `p0`, `p1` and so on, in the order of `parameters()`. The
bias of a `Linear` has the shape `(1, out_features)`.

## Load

```python
model = build()  # the same layers in the same order
model.load_state_dict(np.load("model.npz"))
```

After the load, the model gives the same output as the saved model, bit for bit.

Build the model with the same code as before, because the file holds only the arrays. It does
not hold the layers. `load_state_dict` makes two checks:

- The number of arrays must be the number of parameters. If not, it raises a `ValueError` such
  as `expected 2 arrays, got 4`.
- Each array must have the shape of its parameter. If not, it raises a `ValueError` that gives
  both shapes.

It does not check the kinds of the layers. Two models with parameters of the same shapes in
the same order accept the same file.

## On the GPU

`state_dict()` copies the parameters of a GPU model to the host, and `load_state_dict` copies
arrays to the GPU. Thus one file works for both devices:

```python
gpu_model = build("gpu")
gpu_model.load_state_dict(np.load("model.npz"))  # a file that a CPU model wrote
```

## One parameter

`numpy()` and `assign` do the same for one parameter:

```python
w = model[0].weight.numpy()  # a copy
model[0].weight.assign(w * 0.5)  # the same shape, or a ValueError
```

## Limits

- The state of an optimizer cannot be saved. A new `Adam` starts its moments and its step
  count at zero. The [roadmap](../roadmap.md#06-optimizers-and-losses) plans this.
- Parameters have no names yet, so a file fits only a model with the same order of parameters.
- Ember does not read the files of PyTorch.
- In Mojo, `from_numpy` reads an array into a tensor, but no function writes a tensor to a
  file.
