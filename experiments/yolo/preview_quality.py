"""Compare the frozen detector with v1 Adam or an earlier frozen checkpoint."""

import argparse
import json
from pathlib import Path
import numpy as np

import data
import evaluate
import quality_data
import quality_evaluate
from quality_diagnostics import diagnostics
from preview import render


def test_run(folder, baseline=False):
    events = [
        json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
    ]
    cfg = events[0]["config"]
    (metric,) = [e for e in events if e.get("split") == "test"]
    if cfg["mode"] != "ember" or cfg["optimizer"] != "Adam":
        raise ValueError("Expected Ember Adam checkpoints")
    original = cfg["model"] == "yolo-grid8"
    if baseline and original:
        label = "Original · 128px"
    else:
        if cfg["model"] != "quality-grid" or not events[0].get("checkpoint_sha256"):
            raise ValueError("Expected a frozen held-out evaluation")
        heads = "two heads" if cfg["multiscale"] else "one head"
        name = "Previous" if baseline else "Selected"
        stage = "Deeper" if cfg.get("deeper") else cfg["stage"].upper()
        label = f"{name} · {stage} · {cfg['size']}px · {heads}"
    if original or cfg["dataset"] == "original":
        ds = data.Dataset("test")
        scorer = evaluate
    else:
        ds = quality_data.Dataset(
            "test", size=cfg["size"], multiscale=cfg["multiscale"]
        )
        scorer = quality_evaluate
    if cfg["classes"] != ds.classes or metric["test_sha256"] != ds.manifest_sha256:
        raise ValueError("Class order or test data differ")
    logits = np.load(folder / "logits.npy", mmap_mode="r")
    shape = (25, 8, 8) if scorer is evaluate else ds.shape
    if logits.shape != (len(ds), *shape):
        raise ValueError("Held-out logits differ from expected layout")
    decoded = scorer.decode(logits)
    stats = diagnostics(ds.classes, ds.boxes, decoded, cutoff=metric["score_threshold"])
    score = stats["map50"]
    if score != metric["map50"]:
        raise ValueError("Logged mAP50 does not match test logits")
    predictions = [rows.tolist() for rows in decoded[:6]]
    return ds, label, score, predictions, stats


def summary(name, stats):
    fp = stats["at_recall15"]
    count = f"{fp['fp']:,}" if fp else "unreached"
    recall = stats["at_one_fp"]["small_recall"]
    return (
        f"<p><strong>{name}</strong> · mAP50 {stats['map50']:.2%} · "
        f"{count} false positives at 15% recall · "
        f"{recall:.2%} small-object recall at 1 false positive/image</p>"
    )


def build(baseline, selected, cutoff=0.79):
    old, a, sa, pa, before = test_run(baseline, True)
    new, b, sb, pb, after = test_run(selected)
    if (
        old.ids != new.ids
        or old.classes != new.classes
        or any(
            not np.array_equal(x, y) for x, y in zip(old.boxes, new.boxes, strict=True)
        )
    ):
        raise ValueError("Held-out targets differ")
    page = render(
        old,
        data.SOURCE,
        {b: pb, a: pa},
        {b: sb, a: sa},
        "Adam comparison",
        "FIXED TEST FRAMES",
        cutoff,
    )
    if a.startswith("Previous"):
        overview = (
            f"<small>MATCHED OPERATING POINTS · ALL {len(old):,} TEST IMAGES · "
            f"{before['small']:,} BOXES BELOW 4% OF FRAME AREA</small>"
            + summary("Previous", before)
            + summary("Selected", after)
            + "<small>The slider changes only the six examples below. The same score can mean different things for each model.</small>"
        )
        page = page.replace("</header>", overview + "</header>")
    return page


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("selected", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--score", type=float, default=0.79, help="Initial display cutoff")
    args = p.parse_args()
    page = build(args.baseline, args.selected, args.score)
    with args.out.open("x", encoding="utf-8") as file:
        file.write(page)
    print(args.out)
