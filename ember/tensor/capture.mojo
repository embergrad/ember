"""Capture a training step on the GPU once and replay it.

A step launches dozens to hundreds of small kernels, and each launch costs
the CPU about 6 µs. `capture` runs the body of a step once while the GPU's
context records it into a CUDA (or HIP) graph instead of running it; each
`replay` then submits the whole recorded step with one call.

```mojo
var x = Tensor[F32].zeros([64, 784], gpu)        # inputs of the step
var labels = Tensor[DType.int32].zeros([64], gpu)
var loss = Tensor[F32].zeros([], gpu)            # an output of the step

def step() raises {mut tape, mut opt, imm model, imm x, imm labels, imm loss}:
    opt.zero_grad()
    var l = cross_entropy(tape, model(tape, tape.input(x.view())), labels)
    tape.backward(l)
    opt.step()
    loss.copy_from(tape[l])
    tape.reset()

var graph = capture(gpu, step)
for batch in ...:
    x.copy_from(batch_x)          # outside the graph, before each replay
    labels.copy_from(batch_y)
    graph.replay()
    print(loss.cpu().item())
```

A replay repeats the GPU work of the recording, and nothing else:

- The host code of the body runs once, at the capture. Decisions it takes
  are fixed then: the shapes and which kernels run. Optimizer kernels
  read live group settings. The tape's bookkeeping does not run again.
- Every kernel reads and writes the same addresses at every replay. Inputs
  must be tensors that exist before the capture and that you overwrite in
  place (`copy_from`) between replays; read results from such tensors too.
- Tensors allocated during the recording, such as the tape's values and
  gradients, belong to the graph: their memory stays reserved for it and
  is not reused by other tensors while the graph exists.
- The graph shares the memory of each older tensor that the step uses,
  such as the parameters and the inputs. A replay is thus valid after the
  model, the optimizer and the tape are gone.
- Nothing in the body may wait for the GPU or copy between the host and the
  GPU: `to`, `cpu`, `item` and `copy_from` with a host tensor raise an
  error during the recording.
"""

from std.sys import has_accelerator

from max.gpu.host import DeviceGraph, DeviceGraphBuilder

import ember._spark as spark
from ember.tensor._gpu import (
    GpuMemory,
    _RecordedOptimizer,
    _set_recording,
    _take_optimizers,
    gpu_context,
    is_recording,
    take_kept,
)
from ember.tensor.device import Device


struct StepGraph(Movable):
    """A recorded step, from `capture`.

    The graph keeps the memory of the tensors allocated while it was
    recorded. It also shares the memory of each older tensor that the step
    uses, such as the parameters: a replay is valid after those tensors are
    gone. Drop the graph to release that memory.
    """

    var _graph: DeviceGraph
    var device: Device
    """The GPU the step runs on."""
    var _kept: List[GpuMemory]
    """The memory from before the recording that the step reads or
    writes."""
    var _optimizers: List[_RecordedOptimizer]

    def __init__(
        out self,
        var graph: DeviceGraph,
        device: Device,
        var kept: List[GpuMemory],
        var optimizers: List[_RecordedOptimizer],
    ):
        """Wrap a recorded graph. Internal: use `capture`.

        Args:
            graph: The instantiated graph.
            device: Its GPU.
            kept: The memory from before the recording that the step uses.
            optimizers: The generations of recorded optimizer steps.
        """
        self._graph = graph^
        self.device = device
        self._kept = kept^
        self._optimizers = optimizers^

    def replay(self) raises:
        """Queue the recorded step on the GPU and return without waiting.

        Work queued on the same GPU afterwards, such as copying a result to
        the host, runs after it.

        Raises:
            An error before submission if a recorded optimizer was restored
            or has an incomplete update, or if the driver rejects the graph.
        """
        for ref entry in self._optimizers:
            if entry[0][].generation() != entry[1]:
                raise Error(
                    "optimizer state replaced: recapture the training graph"
                )
            entry[0][].check()
        spark.push[spark.GRAPH_REPLAY]()
        try:
            self._graph.replay()
        finally:
            spark.pop()


def capture(device: Device, body: Some[def() raises]) raises -> StepGraph:
    """Record the GPU work of `body` once, for `StepGraph.replay`.

    `body` runs once, now. While it runs, Ember's operations on `device`
    queue their kernels, copies and allocations into a graph instead of
    running them, so the body computes nothing: its results appear when
    the graph is replayed.

    Args:
        device: The GPU whose work is recorded.
        body: The step. Read the module documentation for what it may do.

    Returns:
        The recorded step.

    Raises:
        An error if `device` is not a GPU, if a capture is already being
        recorded, if `body` raises, or if the driver cannot build the graph.
    """
    if not device.is_gpu():
        raise Error("capture: ", device, " is not a GPU")
    if is_recording():
        raise Error("capture: a step is already being recorded")
    comptime if not has_accelerator():
        raise Error(
            "Ember was compiled without GPU support: Mojo found no GPU when"
            " it compiled Ember"
        )
    else:
        var ctx = gpu_context(device)
        # Finish the work queued so far: the graph must not depend on it.
        ctx.synchronize()

        def build(
            mut builder: DeviceGraphBuilder,
        ) raises {imm body, imm device}:
            _set_recording(device, builder.recording_context())
            try:
                body()
            finally:
                _set_recording(device, None)

        var graph: DeviceGraph
        try:
            graph = DeviceGraph.create(ctx, build)
        except e:
            _ = take_kept()
            _ = _take_optimizers()
            raise e^
        return StepGraph(graph^, device, take_kept(), _take_optimizers())
