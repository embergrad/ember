"""Parameter gradient views and their use in resident formula updates."""

import gc

import numpy as np
import pytest

import ember


@pytest.mark.parametrize("device", ["cpu"] + (["gpu"] if ember.gpu_count() else []))
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_gradient_view_shares_storage_and_outlives_owner(device, dtype):
    p = ember.nn.Parameter(np.ones(37), device=device)
    opt = ember.optim.SGD([p], lr=0.1)
    tape = ember.autograd.Tape(dtype=dtype)
    assert p.grad_tensor() is None
    tape.backward(tape.param(p).sum())
    view = p.grad_tensor()
    assert (view.shape, view.device, view.dtype) == (p.shape, p.device, "float32")
    saved = p.grad
    view.copy_from(np.arange(37))
    np.testing.assert_array_equal(saved, np.ones(37))
    np.testing.assert_array_equal(p.grad, np.arange(37))

    opt.zero_grad()
    assert p.grad_tensor() is None
    tape.reset()
    tape.backward(tape.param(p).sum())
    np.testing.assert_array_equal(view.numpy(), np.ones(37))
    del tape, opt, p
    gc.collect()
    np.testing.assert_array_equal(view.numpy(), np.ones(37))


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
def test_gpu_capture_rejects_cpu_update_before_writing():
    @ember.compile
    def exchange(a, b):
        return b, a

    p = ember.nn.Parameter([3.0])
    state = ember.Tensor.zeros(p.shape)
    with pytest.raises(Exception, match="GPU being captured"):
        ember.capture(lambda: exchange(p, state, out=(p, state)))
    np.testing.assert_array_equal(p.numpy(), [3.0])
    np.testing.assert_array_equal(state.numpy(), [0.0])


@pytest.mark.skipif(not ember.gpu_count(), reason="requires a GPU")
def test_captured_update_keeps_private_velocity_and_reads_fresh_gradients():
    @ember.compile
    def momentum(p, velocity, g, lr):
        v = 0.5 * velocity + g
        return p - lr * v, v

    p = ember.nn.Parameter(np.ones(37), device="gpu")
    x = ember.Tensor.zeros(p.shape, device="gpu")

    def record():
        velocity = ember.Tensor.zeros(p.shape, device="gpu")
        # Compile and exercise the update before capture, with a zero gradient.
        momentum(p, velocity, x, 0.25, out=(p, velocity))
        opt = ember.optim.SGD([p], lr=0.25)
        tape = ember.autograd.Tape()

        def step():
            opt.zero_grad()
            tape.backward((tape.param(p) * tape.input(x)).sum())
            momentum(p, velocity, p.grad_tensor(), 0.25, out=(p, velocity))
            tape.reset()

        return ember.capture(step)

    graph = record()
    gc.collect()
    # Give the allocator a chance to reuse unretained storage.
    guards = [ember.Tensor(np.full(37, 7.0), device="gpu") for _ in range(16)]
    expected = np.ones(37)
    v = np.zeros(37)
    for sign in (1, -1, 2):
        g = sign * np.arange(37, dtype=np.float32)
        x.copy_from(g)
        graph.replay()
        v = 0.5 * v + g
        expected -= 0.25 * v
        np.testing.assert_array_equal(p.numpy(), expected)
    for guard in guards:
        np.testing.assert_array_equal(guard.numpy(), np.full(37, 7.0))
