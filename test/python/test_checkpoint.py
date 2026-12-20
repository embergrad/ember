"""Resume the next update, including new random inputs, on the same device."""

import json
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import ember


def test_rng_snapshot_and_mojo_120_stream():
    ember.seed(123)
    # Captured with the unmodified Ember extension on official Mojo 1.2.0.
    words = [1032395751, 1061138590, 1059307540, 1045649764, 1043361131]
    np.testing.assert_array_equal(ember.rand((5,)).numpy().view(np.uint32), words)
    state = ember.get_rng_state()
    assert state[-1] == 2  # two UInt32 cache lanes left
    normal = ember.randn((7,)).numpy()
    weight = ember.nn.Linear(3, 5).weight.numpy()
    ember.seed(999)
    ember.set_rng_state(state)
    np.testing.assert_array_equal(ember.randn((7,)).numpy(), normal)
    np.testing.assert_array_equal(ember.nn.Linear(3, 5).weight.numpy(), weight)
    before = ember.get_rng_state()
    state[-1] = 5
    for bad in (state, state[:-1], state.astype(np.uint64), state.tolist()):
        with pytest.raises(ValueError):
            ember.set_rng_state(bad)
        np.testing.assert_array_equal(ember.get_rng_state(), before)


def build(kind=ember.optim.Adam, device="cpu"):
    model = ember.nn.Sequential(ember.nn.Linear(3, 3), ember.nn.Linear(3, 3))
    model.register_buffer("marker", ember.Tensor.zeros((1,)))
    model.to(device)
    return model, kind(model.parameters(), lr=0.01)


def update(model, optimizer, device):
    tape = ember.autograd.Tape()
    x = ember.rand((3, 3), device=device)
    y = model(tape.input(x))
    loss = ember.nn.functional.mse_loss(y, np.zeros((3, 3), dtype=np.float32))
    tape.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
    tape.reset()


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("kind", [ember.optim.SGD, ember.optim.Adam])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_resume(tmp_path, kind, device):
    if device == "gpu" and not ember.gpu_count():
        pytest.skip("GPU unavailable")
    path = tmp_path / "run.npz"
    ember.seed(42)
    model, opt = build(kind, device)
    model[1].eval()
    model[0].bias.requires_grad_(False)
    model.marker.copy_from(np.array([2.0], np.float32))
    update(model, opt, device)
    opt.lr = 0.003
    ember.checkpoint.save(path, model, opt, step=1)
    for _ in range(2):
        update(model, opt, device)
    expected_next = ember.randn((3,)).numpy()
    new, resumed = build(kind, device)
    assert ember.checkpoint.load(path, new, resumed) == 1
    assert new.training and new[0].training and not new[1].training
    assert not new[0].bias.requires_grad
    if device == "cpu" and kind is ember.optim.Adam:
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import ember, sys, numpy as np
m = ember.nn.Sequential(ember.nn.Linear(3,3), ember.nn.Linear(3,3))
m.register_buffer("marker", ember.Tensor.zeros((1,)))
opt = ember.optim.Adam(m.parameters(), lr=1.)
assert ember.checkpoint.load(sys.argv[1], m, opt) == 1
assert not m[1].training and not m[0].bias.requires_grad
assert opt.lr == 0.003 and opt.state_dict()["step.0"] == 1
np.save(sys.argv[2], ember.rand((3,3)).numpy())
""",
                path,
                tmp_path / "fresh.npy",
            ],
            check=True,
        )
        snapshot = ember.get_rng_state()
        np.testing.assert_array_equal(
            np.load(tmp_path / "fresh.npy"), ember.rand((3, 3)).numpy()
        )
        ember.set_rng_state(snapshot)
    for _ in range(2):
        update(new, resumed, device)
    same(model.state_dict(named=True), new.state_dict(named=True))
    same(opt.state_dict(), resumed.state_dict())
    np.testing.assert_array_equal(ember.randn((3,)).numpy(), expected_next)


def test_schema_names_the_kind(tmp_path):
    # Checkpoints name the optimizer kind, not the class: AdamW and Adam
    # with decoupled weight decay read each other's files.
    path = tmp_path / "run.npz"
    model, _ = build()
    opt = ember.optim.AdamW(model.parameters(), lr=0.01)
    update(model, opt, "cpu")
    ember.checkpoint.save(path, model, opt, step=1)
    with np.load(path, allow_pickle=False) as archive:
        assert json.loads(archive["schema"].tobytes())["optimizer"] == "Adam"
    new, _ = build()
    resumed = ember.optim.Adam(
        new.parameters(), weight_decay=0.5, decoupled_weight_decay=True
    )
    assert ember.checkpoint.load(path, new, resumed) == 1
    same(opt.state_dict(), resumed.state_dict())
    # An Adam checkpoint without decoupling loads into AdamW with it, as in
    # torch.
    model, coupled = build()
    update(model, coupled, "cpu")
    ember.checkpoint.save(path, model, coupled, step=2)
    new, resumed = build(ember.optim.AdamW)
    assert ember.checkpoint.load(path, new, resumed) == 2
    assert resumed.param_groups[0]["decoupled_weight_decay"] is True
    assert resumed.param_groups[0]["weight_decay"] == 0
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, *build(ember.optim.SGD))


def test_adamw_saves_only_what_it_loads(tmp_path):
    # AdamW decouples every group it loads, so a coupled group whose factor
    # 1 - lr * weight_decay overflows float32 once decoupled cannot be
    # saved: the save raises and leaves the earlier file unchanged.
    path = tmp_path / "run.npz"
    model, opt = build()
    ember.checkpoint.save(path, model, opt, step=1)
    before = path.read_bytes()
    a, b, c, d = model.parameters()
    groups = [
        {"params": [a, b], "decoupled_weight_decay": False, "weight_decay": 1e38},
        {"params": [c, d]},
    ]
    with pytest.raises(ValueError, match="invalid Adam settings"):
        ember.checkpoint.save(path, model, ember.optim.AdamW(groups, lr=10), step=2)
    assert path.read_bytes() == before
    # Adam keeps the group coupled, so the same settings save.
    ember.checkpoint.save(path, model, ember.optim.Adam(groups, lr=10), step=2)
    assert path.read_bytes() != before


def test_invalid_checkpoint_preserves_state(tmp_path):
    path = tmp_path / "run.npz"
    model, opt = build()
    update(model, opt, "cpu")
    ember.checkpoint.save(path, model, opt, step=1)
    with np.load(path, allow_pickle=False) as archive:
        values = dict(archive)
    dst, new = build()
    dst.eval()
    weights, settings, rng = dst.state_dict(), new.state_dict(), ember.get_rng_state()
    a, b, c, d = dst.parameters()
    wrong = ember.optim.Adam([c, b, a, d], lr=0.01)
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, dst, wrong)
    for key, bad in [
        ("schema", values["schema"] ^ 1),
        ("rng", np.full(11, 5, np.uint32)),
        ("step", np.array(-1, np.int64)),
        ("step", np.array(1.0)),
        ("training", values["training"] + 2),
        ("optimizer.version", np.array(-1, np.int64)),
        ("optimizer.exp_avg_sq.0", -np.ones_like(values["optimizer.exp_avg_sq.0"])),
        ("model.0.weight", np.array([None], object)),
        ("model.0.weight", np.full_like(values["model.0.weight"], np.nan)),
        ("extra", np.array(1)),
        ("step", None),
    ]:
        broken = values.copy()
        if bad is None:
            del broken[key]
        else:
            broken[key] = bad
        np.savez(path, **broken)
        with pytest.raises(ValueError):
            ember.checkpoint.load(path, dst, new)
        same(dst.state_dict(), weights)
        same(new.state_dict(), settings)
        assert not dst.training
        np.testing.assert_array_equal(ember.get_rng_state(), rng)
    with zipfile.ZipFile(path, "a") as z, pytest.warns(UserWarning):
        z.writestr("rng.npy", b"")
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, dst, new)
    path.write_bytes(b"bad magic")
    with pytest.raises(ValueError):
        ember.checkpoint.load(path, dst, new)
    for bad in (-1, True, 2**63):
        with pytest.raises(ValueError):
            ember.checkpoint.save(path, model, opt, step=bad)
