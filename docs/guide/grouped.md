# Group GPU transfers

A captured training step normally uploads one mini-batch, runs one update and reads one loss.
`ember.data.GroupedStep` uploads several mini-batches together, still runs **one update per
mini-batch**, and reads their losses together. The losses, weights and optimizer state are the
same as without grouping.

Grouping is an option of Ember 0.5.7 and later for one GPU. Nothing changes unless you use it.

## Know what you give up

- **Losses arrive once per group.** With groups of 16, you see the first loss only after 16
  updates. A loss that becomes NaN in update 1 is visible after update 16.
- **Each group needs extra GPU memory** for its inputs and losses. For groups of 16 with 64
  MNIST images each, as float32 pixels and int32 labels, this is
  16 × (64 × 784 × 4 + 64 × 4 + 4) = 3,215,424 bytes, about 3.2 MB.

Grouping saves waits between the CPU and the GPU, not GPU work. It can help when a step is
short compared with its transfers. Measure your own model with both sizes before you keep it.
If filling and uploading the next batch takes the time, try [overlapping uploads](pipeline.md)
instead.

## Train in groups

The code comes from
[`examples/grouped_step.py`](https://github.com/nico-byte/ember/blob/master/examples/grouped_step.py).
Write a function that receives the input tensors and the loss tensor of one mini-batch, and
returns the update. The update must copy its loss into `loss_out`:

```python
--8<-- "examples/grouped_step.py:step"
```

Each input is a pair of the shape of one example and its dtype, as for
[`BatchPipeline`](pipeline.md). Then pass each group as NumPy arrays of shape
`(count, batch_size, ...)`:

```python
--8<-- "examples/grouped_step.py:run"
```

Five mini-batches in groups of two make three calls, with 2, 2 and 1 mini-batches. They run
five updates and read losses three times. `run` returns a new float32 array with one loss per
mini-batch, in order.

`prepare` captures the update once. If you leave it out, the first `run` does it. The arrays
must have exactly the declared dtypes, because `run` does not convert them. The default
`group_size=1` uploads and reads every mini-batch by itself.

## Handle a partial mini-batch

A short **group** is fine. A short **mini-batch** is not, because the captured update has a
fixed shape. Run it as an ordinary step, or drop it. Do not pad it, since padding changes the
loss and the gradients.

```python
--8<-- "examples/grouped_step.py:partial"
```

## End a group where you need control

No Python code runs between the updates of a group. End the group before anything that must
happen between two updates:

- A scheduler call. The new rate applies from the next group on, without a new capture.
- A [checkpoint](save-load.md#resume-a-schedule). Save after `run` returns.
- A decision that needs the last loss, such as stopping early. Use groups of 1 for this.

Here the rate halves after update 3, so the groups have 2, 1 and 2 mini-batches:

```python
--8<-- "examples/grouped_step.py:schedule"
```

After you restore a checkpoint, build a new `GroupedStep`. The old one captured the optimizer
before the restore and raises an error.

## Recover from a failed group

If an upload or an update fails, `run` starts no further updates, waits for the GPU and raises
`GroupedStepError`:

```python
--8<-- "examples/grouped_step.py:error"
```

**Never pass the whole group again.** Its first `submitted` updates may already have changed
the model. What to do next depends on `losses`:

| `error.losses` | Meaning | Next step |
| --- | --- | --- |
| An array | These updates finished. The array has their losses. | Fix the cause in `error.__cause__`, then decide where to continue. |
| `None` | Ember could not confirm what finished. | Restore a checkpoint and build a new `GroupedStep`. |

Restore a checkpoint also after you interrupt a group, for example with Ctrl+C. Wrong shapes,
dtypes or counts raise a `ValueError` or `TypeError` before anything is uploaded.

## Group transfers in Mojo

Mojo has no `GroupedStep`. Write the same pattern with `copy_from` and a
[captured step](training.md#capturing-the-step). The code comes from
[`examples/grouped_step.mojo`](https://github.com/nico-byte/ember/blob/master/examples/grouped_step.mojo).
First create the tensors of the captured step and the group:

```mojo
--8<-- "examples/grouped_step.mojo:buffers"
```

Capture a step that reads `x` and `y` and copies its loss into `loss`. Then upload each group
once, and copy each mini-batch into place on the GPU before its replay:

```mojo
--8<-- "examples/grouped_step.mojo:groups"
```

Copies between the host and the GPU wait until they finish. Copies on the GPU join its queue
and run in order with the replays. Save each loss before the next replay overwrites it.
