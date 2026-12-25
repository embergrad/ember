# Overlap training uploads

Use `ember.data.BatchPipeline` when each GPU training step needs a new
batch from host memory. While one step runs, Python fills a second slot
and Ember uploads it on a separate GPU stream. Input order and optimizer
update order stay fixed. Ordinary `Tensor.copy_from` calls keep their
existing synchronization.

## A training loop

This example shares one model and SGD optimizer across all slots. The
step factory receives one tensor per input and creates a separate tape
and loss buffer per slot. GPU execution captures a graph for each full
slot and runs the last three examples eagerly. CPU execution runs all
steps eagerly.

```python
--8<-- "examples/batch_pipeline.py"
```

Each input specification omits the batch dimension. For example,
`((), "int32")` describes one integer label per example. Use positive
dimensions with `float32`, `int32`, `int64` or `bool`. Call
`batches.prepare(len(order))` before timing to exclude slot allocation
and graph capture. Include CPU staging and final stream completion in
end-to-end measurements.

To try the synchronous fallback with GPUs hidden, run
`CUDA_VISIBLE_DEVICES='' python examples/batch_pipeline.py` from the
repository root in a shell with Ember installed.

## Ordering and ownership

- Write every element in `fill`. The NumPy arrays are borrowed for the
  callback only. Never retain, resize or access them outside it.
- Give labels that need more than 32 bits an `int64` slot. `fill` writes
  into NumPy arrays of the slot's dtype, so NumPy can wrap a wide label
  in an `int32` slot before Ember sees it.
- Return owned results from `read` if you need them after slot reuse.
  Keep all model updates in `launch`. The next batch may already be
  staged when a result arrives. If staging fails, the current step may
  already have updated the model.
- Run one iterator at a time. If you stop early, close the iterator
  before starting another run. Exiting the context drains queued work.
- Budget pinned host memory and device memory for up to two full slots
  plus a separate exact-sized tail. Use `overlap=False` for one
  synchronous full slot when pinned memory or additional queues are
  unavailable. CPU input always uses synchronous copies.

## Explicit transfers

For applications that own their scheduling, queue zero handles ordinary
Ember operations and graph replay. Indices 1 through 31 select additional
MAX contexts created lazily and cached per GPU. Initialize these queues
from one thread. Keep transfers and event operations outside graph capture.
Match the GPU, shape and dtype of the source and contiguous destination.

```python
import ember

compute = ember.gpu.Stream()
upload = ember.gpu.Stream(index=1)
x = ember.Tensor.zeros((3,), device="gpu")
host = ember.gpu.PinnedBuffer(x.shape)
host.numpy()[:] = [1, 2, 3]
upload.wait_event(compute.record_event())
done = upload.copy_from_async(x, host)
compute.wait_event(done)
print(x.numpy())
done.synchronize()
```

The first wait orders the copy after destination initialization. The
second orders GPU reads after the upload. Before writing to the host
buffer through **any alias**, wait for `done.synchronize()` on the CPU.
NumPy views keep the allocation alive. Keep the upload event until
completion, since releasing the last reference can block.

The same ordering applies in Mojo. Keep the host buffer alive while
using its unsafe pointer.

```mojo
from ember.tensor import Stream, PinnedBuffer, Device, Tensor

def main() raises:
    var dev = Device.gpu()
    var compute = Stream(dev)
    var upload = Stream(dev, 1)
    var x = Tensor[DType.float32].zeros([3], dev)
    var host = PinnedBuffer[DType.float32]([3], dev)
    for i in range(3):
        host.unsafe_ptr().unsafe_store(i, Float32(i + 1))
    upload.wait_event(compute.record_event())
    var done = upload.copy_from_async(x, host)
    compute.wait_event(done)
    print(x.cpu().load(0))
    done.synchronize()
```
