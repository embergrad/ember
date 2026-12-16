"""Indexed stream ordering, storage lifetime and invalid transfers."""

from ember.tensor import (
    Device,
    Event,
    PinnedBuffer,
    Stream,
    Tensor,
    capture,
    gpu_count,
)
from test.utils.test_results import TensorTestResults

comptime D = DType.float32
comptime T = Tensor[D]


def _send(queue: Stream, mut dst: T, value: Float32) raises -> Event:
    var host = PinnedBuffer[D]([1, 3], Device.gpu())
    for i in range(3):
        host.unsafe_ptr().unsafe_store(i, value)
    return queue.copy_from_async(dst, host)


def _temporary(queue: Stream, compute: Stream) raises -> Event:
    var dst = T.zeros([1, 3], Device.gpu())
    queue.wait_event(compute.record_event())
    # Neither tensor nor pinned source escapes the function.
    return _send(queue, dst, 2)


def stream_test() raises:
    var results = TensorTestResults()
    var gpu = Device.gpu()
    comptime for i in range(5):
        var rejected = False
        try:
            comptime if i == 0:
                _ = Stream(Device.cpu())
            elif i == 1:
                _ = Stream(gpu, -1)
            elif i == 2:
                _ = Stream(gpu, 32)
            elif i == 3:
                _ = PinnedBuffer[D]([Int.MAX, 2], gpu)
            else:
                _ = PinnedBuffer[D]([-1], gpu)
        except:
            rejected = True
        results.assert_close(1.0 if rejected else 0.0, 1, "invalid constructor")
    if gpu_count():
        var compute = Stream(gpu)
        var upload = Stream(gpu, 1)
        # Getting the pointer is the last direct access to its owner. The
        # borrow must keep the pages alive through the following store.
        var pinned = PinnedBuffer[D]([1 << 20], gpu)
        var p = pinned.unsafe_ptr()
        p.unsafe_store(0, 42)
        results.assert_close(Float64(p.unsafe_load(0)[0]), 42, "last borrow")
        var temporary = _temporary(Stream(gpu, 2), compute)
        temporary.synchronize()
        var x = T.zeros([2, 5], gpu)
        var dst = x.slice(1, 1, 1, 3)
        var before = x._version()
        upload.wait_event(compute.record_event())
        var done = _send(upload, dst, 7)
        compute.wait_event(done)
        var y = x.cpu()
        done.synchronize()
        done.synchronize()
        results.assert_close(
            Float64(x._version() - before), 1, "shared version"
        )
        for i in range(y.size):
            results.assert_close(
                Float64(y.load(i)), 7.0 if 6 <= i <= 8 else 0.0, "offset"
            )
        _ = _send(upload, dst, 9)
        results.assert_close(
            Float64(x.cpu().load(6)), 9, "discarded event drains"
        )
        var gaps = x.slice(0, 1, 2, 2)
        var cpu = T([1, 3])
        var host = PinnedBuffer[D]([2, 2], gpu)
        var empty = T.zeros([0], gpu)
        _ = upload.copy_from_async(empty, PinnedBuffer[D]([0], gpu))

        def body() raises {imm upload}:
            upload.synchronize()

        comptime for j in range(4):
            var rejected = False
            try:
                comptime if j == 0:
                    _ = upload.copy_from_async(gaps, host)
                elif j == 1:
                    _ = upload.copy_from_async(dst, host)
                elif j == 2:
                    _ = _send(upload, cpu, 4)
                else:
                    _ = capture(gpu, body)
            except:
                rejected = True
            results.assert_close(
                1.0 if rejected else 0.0, 1, "invalid stream use"
            )
        upload.synchronize()
        compute.synchronize()
    results.print_summary()
    if results.failed:
        raise Error("stream checks failed")
