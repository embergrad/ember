"""Tensor storage and view contracts on both devices."""

import numpy as np
import pytest

import ember


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    if request.param == "gpu" and not ember.gpu_count():
        pytest.skip("GPU unavailable")
    return request.param


@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_permuted_copies_and_lifetime(device, dtype):
    data = np.arange(60, dtype=dtype).reshape(3, 4, 5)
    view = ember.Tensor(data, device=device).permute(-1, 0, 1)
    assert view.shape == (5, 3, 4)
    assert view.stride() == (1, 20, 5)
    assert view.stride(-1) == 5
    assert not view.is_contiguous()
    expected = data.transpose(2, 0, 1)
    np.testing.assert_array_equal(view.numpy(), expected)
    packed = view.contiguous()
    assert packed.is_contiguous()
    assert packed.device == view.device
    assert packed.numpy().dtype == dtype
    base = ember.Tensor.zeros(data.shape, dtype=view.dtype, device=device)
    dest = base.permute((2, 0, 1))
    dest.copy_from(view)
    np.testing.assert_array_equal(base.numpy(), data)
    dest.copy_from(expected + 1)
    np.testing.assert_array_equal(base.numpy(), data + 1)
    view.copy_from(expected + 2)
    np.testing.assert_array_equal(packed.numpy(), expected)
    np.testing.assert_array_equal(view.to("cpu").numpy(), expected + 2)


def test_offset_aliases_and_independent_copies(device):
    data = np.arange(24, dtype=np.float32).reshape(4, 6)
    base = ember.Tensor(data, device=device)
    rect = base.slice(1, 1, 3, 5).slice(1, 1, 2, 4)
    assert rect.storage_offset() == 14
    assert rect.view().stride() == (6, 1)
    row = rect.slice(1, 0, 1, 4).contiguous().view(2, -1)
    assert row.storage_offset() == 20
    assert row.shape == (2, 2)
    copied = row.clone()
    reshaped = row.reshape((4,))
    transposed = row.T
    row.unsqueeze(-1).squeeze().copy_from(np.zeros((2, 2)))
    np.testing.assert_array_equal(base.numpy()[3, 2:], np.zeros(4))
    np.testing.assert_array_equal(copied.numpy(), data[3, 2:].reshape(2, 2))
    np.testing.assert_array_equal(reshaped.numpy(), data[3, 2:])
    np.testing.assert_array_equal(transposed.numpy(), copied.numpy().T)


def test_invalid_views_and_overlap_leave_storage_intact(device):
    data = np.arange(9, dtype=np.float32).reshape(3, 3)
    t = ember.Tensor(data, device=device)
    with pytest.raises(Exception, match="overlap"):
        t.copy_from(t.permute(1, 0))
    with pytest.raises(Exception, match="contiguous"):
        t.permute(1, 0).view(-1)
    with pytest.raises(Exception, match="repeated"):
        t.permute(0, -2)
    with pytest.raises(Exception, match="out of range"):
        t.unsqueeze(-4)
    with pytest.raises(ValueError):
        t.reshape(-1, -1)
    np.testing.assert_array_equal(t.numpy(), data)
    np.testing.assert_array_equal(t.transpose(-1, 0).numpy(), data.T)


def test_empty_and_scalar(device):
    t = ember.Tensor.zeros((0, 1, 3), device=device)
    assert t.squeeze(0).shape == (0, 1, 3)
    assert t.squeeze().shape == (0, 3)
    assert t.permute(2, 1, 0).numpy().shape == (3, 1, 0)
    t.permute(2, 1, 0).copy_from(ember.Tensor.zeros((3, 1, 0), device=device))
    with pytest.raises(ValueError):
        t.reshape(-1, 0)
    x = ember.Tensor(4, device=device)
    assert x.shape == ()
    x.unsqueeze(0).squeeze(-1).copy_from(7)
    assert x.item() == 7


def test_strided_aliases_and_cross_row_overlap(device):
    data = np.arange(32, dtype=np.int32).reshape(4, 8)
    owner = ember.Tensor(data, device=device)
    a = owner.slice(0, 0, 3, 2).permute(1, 0)
    b = owner.slice(1, 0, 3, 2).permute(1, 0)
    with pytest.raises(Exception, match="overlap"):
        b.copy_from(a)
    np.testing.assert_array_equal(owner.numpy(), data)
    # Different singleton strides describe identical element addresses.
    a.unsqueeze(0).copy_from(a.unsqueeze(-1).permute(2, 0, 1))
    owner.slice(0, 4, 3, 2).permute(1, 0).copy_from(a)
    data[:3, 4:6] = data[:3, :2]
    np.testing.assert_array_equal(owner.numpy(), data)


@pytest.mark.skipif(not ember.gpu_count(), reason="GPU unavailable")
def test_graph_replays_strided_copy():
    x = ember.Tensor.zeros((2, 3), device="gpu")
    y = ember.Tensor.zeros((3, 2), device="gpu")
    graph = ember.capture(lambda: y.copy_from(x.permute(1, 0)))
    for i in range(2):
        data = np.arange(6, dtype=np.float32).reshape(2, 3) + i
        x.copy_from(data)
        graph.replay()
        np.testing.assert_array_equal(y.numpy(), data.T)
