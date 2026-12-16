"""Check source pixel mapping and the CPU checkpoint/CLI path."""

import json

import numpy as np
import pytest
from PIL import Image

import predict


def test_predict_rectangular_image(tmp_path):
    path = tmp_path / "wide.png"
    Image.new("RGB", (320, 160), (0, 128, 255)).save(path)

    def fake(images):
        assert images.shape == (1, 3, 128, 128)
        assert images.dtype == np.float32 and images.flags.c_contiguous
        np.testing.assert_allclose(images[0, :, 0, 0], [0, 128 / 255, 1])
        logits = np.full((1, 25, 8, 8), -20.0, np.float32)
        logits[0, :5, 2, 4] = 0
        logits[0, 7, 2, 4] = 0
        return logits

    row = predict.predict(fake, ["A", "B", "C"], path, 0.2)
    assert row["detections"] == [
        {"class": "C", "score": 0.25, "xyxy": [140, 30, 220, 70]}
    ]
    assert not predict.predict(fake, ["A", "B", "C"], path, 0.3)["detections"]


def test_cli_cpu(tmp_path, capsys):
    pytest.importorskip("ember")
    from train import save

    ckpt = tmp_path / "final.npz"
    state = predict.build_model(20, device="cpu").state_dict()
    save(
        ckpt,
        state,
        model="yolo-grid8",
        classes=[str(i) for i in range(20)],
        epochs=1,
        seed=42,
        size=128,
    )
    path = tmp_path / "test.jpg"
    Image.new("L", (16, 20), 128).save(path)
    predict.main([str(ckpt), str(path), str(path), "--score", "0"])
    a, b = map(json.loads, capsys.readouterr().out.splitlines())
    assert a == b and a["detections"]
    assert a["width"] == 16 and a["height"] == 20
