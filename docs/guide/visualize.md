# Showing the graph

A tape records each operation of the forward pass. Three functions show what it recorded:
a summary table, a Graphviz file and a JSON file for the viewer on this page. The code comes
from [`examples/visualize.mojo`](https://github.com/nico-byte/ember/blob/master/examples/visualize.mojo).
It records one training step of the [SD19](../experiments/sd19.md) network.

Run `make visualize` from the repository root to write `tape.dot` and
`tape.json` under `build/examples/`.

```mojo
--8<-- "examples/visualize.mojo:record"
```

`Linear(..., name="fc1")` names the parameters `fc1.weight` and `fc1.bias`. `tape.set_name`
names any other value. A value without a name shows as `%` and its id, e.g. `%3`.

## The summary

```text
#  op             inputs                   output            keeps
0  linear         x, fc1.weight, fc1.bias  %3 [128, 1024]    x, fc1.weight
1  relu           %3                       h [128, 1024]     h
2  linear         h, fc2.weight, fc2.bias  logits [128, 10]  h, fc2.weight
3  cross_entropy  logits                   loss []           d_cross_entropy
parameters 16,788,490 | kept 8.9 MB | grads 68.2 MB
```

Each row is one node. **keeps** gives the values whose data the backward function reads.
`linear` keeps its input and weight, `relu` keeps its output, and `cross_entropy` keeps the
gradient that it calculated in the forward pass. These values must not change until
`tape.reset()`. The backward pass frees the other outputs of operations at its start, and a
kept output after the last node that reads it.

The last line gives three totals:

| Total      | Meaning                                                                                   |
| ---------- | ----------------------------------------------------------------------------------------- |
| parameters | The number of elements of the parameters on the tape.                                     |
| kept       | The memory of the kept values. Parameters are not counted: they belong to their layers.   |
| grads      | The memory of the gradients that the backward pass wrote, the parameter gradients included. |

The same numbers come from `tape.parameter_count()`, `tape.kept_bytes()` and
`tape.grad_bytes()`. Here, the 8.4 MB input batch is most of the kept memory, and the
67.1 MB gradient of `fc1.weight` is most of the gradient memory.

## Graphviz

`tape.write_dot("tape.dot")` writes the graph in the DOT language. If
[Graphviz](https://graphviz.org) is installed, `dot -Tsvg tape.dot -o tape.svg` draws it.
Values are boxes, operations are ellipses, parameters are orange, inputs are gray, and kept
values have a thick border. `tape.dot()` returns the same text as a string.

## The viewer

`tape.write_json("tape.json")` writes the graph as JSON. The viewer below draws such a file
in the browser, without Graphviz. It shows the tape of the snippet above. Open your own
`tape.json` to draw another model. Hold the pointer over a box for its size and flags.

<div class="tape-viewer" data-src="../../assets/tape-sd19.json" markdown="0">
<label>Open a tape.json: <input type="file" accept=".json,application/json"></label>
</div>

In the viewer, a thick teal border marks a kept value. A dashed edge goes to an operation
from a value that it keeps but does not read as an input, such as the gradient of
`cross_entropy`.

The tape keeps what it recorded alive. Tensor memory is reference-counted, and the tape holds
views of the inputs, such as `batch.view()`, and references to the parameters. So the model
and the batch may be destroyed before the backward pass, and the snippet needs no extra code
to keep them.
