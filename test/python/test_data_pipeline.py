"""Transfer ownership, queue ordering and reusable training slots."""

import gc

import numpy as np
import pytest

import ember
from ember.data import BatchPipeline
from ember.gpu import PinnedBuffer, Stream

GPU = pytest.mark.skipif(ember.gpu_count() == 0, reason="requires a GPU")
SPECS = [((2,), "float32"), ((), "int32")]


def fill(items, x, y):
    y[:] = items
    x[:, 0] = y
    x[:, 1] = -y


def recorded_step(calls, *, capture=False):
    def factory(x, y):
        calls.append(("make", x.shape[0]))
        output = ember.Tensor.zeros(x.shape, device=x.device)

        def copy():
            output.copy_from(x)

        run = ember.capture(copy).replay if capture else copy

        def launch():
            calls.append(("run", x.shape[0]))
            run()

        def read():
            calls.append(("read", x.shape[0]))
            return output.numpy(), y.numpy()

        return launch, read

    return factory


def check_batches(pipe):
    items = np.array([3, 5, 0, 9, 7, 1, 4], dtype=np.int32)
    for order in (items, items[::-1]):
        batches = list(pipe.run(order, fill))
        assert [len(x) for x, _ in batches] == [2, 2, 2, 1]
        # Returned copies survive host and device slot reuse.
        for indices, (x, y) in batches:
            np.testing.assert_array_equal(y, indices)
            np.testing.assert_array_equal(x[:, 0], indices)
            np.testing.assert_array_equal(x[:, 1], -indices)


def test_cpu_sync_order_and_reuse():
    calls = []
    with BatchPipeline(2, SPECS, recorded_step(calls)) as pipe:
        assert not pipe.overlap
        assert not list(pipe.run([], fill))
        pipe.prepare(7)
        check_batches(pipe)
    assert calls[:2] == [("make", 2), ("make", 1)]
    assert calls[2:] == [(op, n) for n in (2, 2, 2, 1) * 2 for op in ("run", "read")]


def test_early_exit_and_reentry():
    calls = []
    pipeline = BatchPipeline(2, SPECS, recorded_step(calls))
    with pytest.raises(RuntimeError):
        pipeline.prepare(2)
    with pipeline:
        iterator = pipeline.run(range(6), fill)
        next(iterator)
        with pytest.raises(RuntimeError):
            pipeline.prepare(4)
        with pytest.raises(RuntimeError):
            next(pipeline.run(range(6), fill))
        iterator.close()
        second = pipeline.run(range(6), fill)
        next(second)
    with pipeline:
        with pytest.raises(RuntimeError):
            next(second)
        assert len(list(pipeline.run(range(1), fill))) == 1
    assert calls.count(("run", 2)) == 2


def test_invalid_requests_before_allocation():
    for args in ([((), "float64")], [((-1,), "float32")], []):
        with pytest.raises(ValueError):
            BatchPipeline(3, args, lambda *_: None)
    for index in (-1, 32):
        with pytest.raises(ValueError):
            Stream(index=index)
    with pytest.raises(ValueError):
        PinnedBuffer((2,), device="cpu")
    with pytest.raises(ValueError):
        PinnedBuffer((2**62, 2), dtype="int64")


@GPU
@pytest.mark.parametrize("dtype", ["float32", "int32", "int64", "bool"])
def test_pinned_owner_and_async_copy(dtype):
    compute, transfer = Stream(), Stream("cuda:0", index=1)
    dst = ember.Tensor.zeros((8, 2), dtype, "gpu")
    src = PinnedBuffer(dst.shape, dtype)
    view = src.numpy()
    pattern = np.arange(16).reshape(8, 2).astype(dtype)
    view[:] = pattern
    assert np.shares_memory(view, src.numpy())
    transfer.wait_event(compute.record_event())
    pending = transfer.copy_from_async(dst, src)
    del src
    compute.wait_event(pending)
    np.testing.assert_array_equal(dst.numpy(), pattern)
    pending.synchronize()
    del pending
    gc.collect()
    np.testing.assert_array_equal(view, pattern)
    view.fill(0)
    np.testing.assert_array_equal(dst.numpy(), pattern)


@GPU
def test_upload_contract():
    transfer = Stream(index=1)
    dst = ember.Tensor.zeros((2, 3), device="gpu")
    src = PinnedBuffer(dst.shape)
    for other in (PinnedBuffer((3, 2)), PinnedBuffer(dst.shape, "int32")):
        with pytest.raises(ValueError):
            transfer.copy_from_async(dst, other)
    with pytest.raises(ValueError):
        transfer.copy_from_async(ember.Tensor.zeros(dst.shape), src)
    with pytest.raises(TypeError):
        transfer.copy_from_async(dst, src.numpy())
    with pytest.raises(Exception, match="capture"):
        ember.capture(lambda: transfer.copy_from_async(dst, src))


@GPU
@pytest.mark.parametrize("overlap", [True, False])
def test_graph_and_tail(overlap):
    calls = []
    with BatchPipeline(
        2, SPECS, recorded_step(calls, capture=True), device="gpu", overlap=overlap
    ) as pipe:
        assert pipe.overlap == overlap
        check_batches(pipe)
    assert calls.count(("make", 2)) == (2 if overlap else 1)


@GPU
def test_slot_reuse_waits_for_reads_enqueued_after_launch(monkeypatch):
    enqueued = []
    events = []
    waits = []
    record = Stream.record_event
    wait = Stream.wait_event

    def record_after_read(stream):
        event = record(stream)
        events.append((len(enqueued), event))
        return event

    def track_wait(stream, event):
        waits.append(event)
        wait(stream, event)

    def factory(x, y):
        def read():
            # Retain independent results but defer all CPU reads until drain.
            result = ember.Tensor.zeros(y.shape, "int32", "gpu")
            result.copy_from(y)
            enqueued.append(result)
            return result

        return lambda: None, read

    monkeypatch.setattr(Stream, "record_event", record_after_read)
    monkeypatch.setattr(Stream, "wait_event", track_wait)
    with BatchPipeline(2, SPECS, factory, device="gpu") as pipe:
        batches = list(pipe.run(range(10), fill))
    for items, result in batches:
        np.testing.assert_array_equal(result.numpy(), list(items))
    # Batches 3, 4 and 5 overwrite inputs last used by 1, 2 and 3.
    assert [n for n, event in events if n and event in waits] == [1, 2, 3]


@GPU
def test_failed_prefetch_completes_launched_update():
    calls = []

    def fail(items, x, y):
        if items[0] == 2:
            raise RuntimeError("prefetch failed")
        fill(items, x, y)

    with BatchPipeline(2, SPECS, recorded_step(calls), device="gpu") as pipe:
        with pytest.raises(RuntimeError, match="prefetch failed"):
            list(pipe.run(range(4), fail))
        assert calls[-2:] == [("run", 2), ("read", 2)]
        check_batches(pipe)
