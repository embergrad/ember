"""Explicit tuning validates shapes and never uses caller training tensors."""

import pytest

import ember
from ember.gpu import TuningResult, autotune, clear_autotune

GPU = pytest.mark.skipif(ember.gpu_count() == 0, reason="requires a GPU")
POOL = "pool2_relu_backward"
SHAPE = (9, 3, 44, 64)


def test_reject_invalid_trials_before_device_setup():
    with pytest.raises(ValueError):
        autotune(POOL, SHAPE, device="cpu")
    with pytest.raises(TypeError):
        autotune("rgb3_forward", SHAPE, out_channels=16, bias=1)
    for op, shape, kwargs in [
        ("other", SHAPE, {}),
        (POOL, (8, 3, 11, 12), {}),
        (POOL, (8, 3, 10, 11), {}),
        (POOL, (1 << 20, 32, 32, 32), {}),
        (POOL, SHAPE, {"out_channels": 16}),
        ("rgb3_forward", SHAPE, {"out_channels": 8}),
        ("rgb3_forward", SHAPE, {"out_channels": 16, "accumulate": True}),
        ("rgb3_wgrad", SHAPE, {"out_channels": 16, "bias": True}),
    ]:
        with pytest.raises(Exception, match="unsupported|autotune|bias"):
            autotune(op, shape, **kwargs)


@GPU
def test_decisions_are_explicit_and_keyed():
    clear_autotune()
    try:
        cases = [
            (POOL, {}),
            ("rgb3_forward", {"out_channels": 16}),
            ("rgb3_forward", {"out_channels": 16, "bias": True}),
            ("rgb3_forward", {"out_channels": 32, "bias": True}),
            ("rgb3_wgrad", {"out_channels": 16}),
            ("rgb3_wgrad", {"out_channels": 16, "accumulate": True}),
        ]
        for op, options in cases:
            result = autotune(op, SHAPE, **options)
            assert isinstance(result, TuningResult)
            if result.source == "disabled":
                assert not result.specialized
                assert result.generic_us == result.specialized_us == 0
                continue
            assert result.source == "measured"
            assert result.generic_us > 0 and result.specialized_us > 0
            assert autotune(op, SHAPE, **options) == TuningResult(
                "cached", result.specialized, result.generic_us, result.specialized_us
            )
        clear_autotune()
        assert autotune(POOL, SHAPE).source in {"disabled", "measured"}
    finally:
        clear_autotune()


@GPU
def test_fixed_shapes_and_capture():
    for op, shape, options in [
        (POOL, (80, 16, 128, 128), {}),
        ("rgb3_forward", (128, 3, 128, 128), {"out_channels": 16}),
        ("rgb3_wgrad", (80, 3, 128, 128), {"out_channels": 16}),
    ]:
        result = autotune(op, shape, **options)
        assert result.source in {"fixed", "disabled"}
        assert result.specialized == (result.source == "fixed")
        assert result.generic_us == result.specialized_us == 0
    with pytest.raises(Exception, match="capture"):
        ember.capture(lambda: autotune(POOL, SHAPE))
    with pytest.raises(Exception, match="capture"):
        ember.capture(clear_autotune)
