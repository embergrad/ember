"""Exercise the quality checkpoint path independently of GPU selection."""

import json
import pytest
from PIL import Image


@pytest.mark.parametrize(
    "size,multiscale,deeper,pyramid",
    [
        (128, False, False, False),
        (160, True, False, False),
        (128, True, True, False),
        (128, False, True, False),
        (256, True, True, True),
    ],
)
def test_quality_cpu(tmp_path, capsys, size, multiscale, deeper, pyramid):
    pytest.importorskip("ember")
    import predict_quality
    from train import save

    model = predict_quality.build_model(
        20,
        seed=42,
        device="cpu",
        bn=True,
        multiscale=multiscale,
        deeper=deeper,
        pyramid=pyramid,
    )
    state = model.state_dict()
    ckpt = tmp_path / "best.npz"
    cfg = dict(
        stage="iou",
        model="quality-grid",
        size=size,
        seed=42,
        multiscale=multiscale,
        classes=[str(i) for i in range(20)],
    )
    if deeper:
        cfg["deeper"] = True
    if pyramid:
        cfg["pyramid"] = True
    save(ckpt, state, config=cfg, epoch=1)
    image = tmp_path / "frame.png"
    Image.new("RGB", (96, 48), (50, 70, 90)).save(image)
    predict_quality.main([str(ckpt), str(image), "--score", "0"])
    result = json.loads(capsys.readouterr().out)
    assert result["detections"]
    for row in result["detections"]:
        x0, y0, x1, y1 = row["xyxy"]
        assert 0 <= x0 < x1 <= 96 and 0 <= y0 < y1 <= 48
        assert row["class"] in cfg["classes"] and 0 <= row["score"] <= 1
