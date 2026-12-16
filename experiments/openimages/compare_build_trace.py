"""Trace 32 stock Ember graph calls for symbol-level comparison.

Only step IDs are attached. Use profile_steps.py with a Spark-enabled build
for operation names. Keep instrumented results separate from timing controls.
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    import train
    from loader import Dataset
    from torch_train import LR, digest
    from profile_steps import check, timestamp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=train.ROOT)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--spark",
        type=Path,
        required=True,
        help="Spark checkout with built native/libspark.so",
    )
    args = parser.parse_args()
    folder = args.run_dir
    import ember

    d = args.root
    if hasattr(ctypes.CDLL(ember._ext.__file__), "spark_push"):
        raise RuntimeError("Use the uninstrumented extension for this comparison")
    folder.mkdir(parents=True)
    cfg = dict(
        backend="ember",
        mode="graph",
        batch_size=128,
        image_size=128,
        lr=LR,
        precision="bfloat16",
        seed=42,
        epoch=1,
        warmup=48,
        steps=32,
        traced=True,
        version=ember.__version__,
        extension_sha256=hashlib.sha256(
            Path(ember._ext.__file__).read_bytes()
        ).hexdigest(),
    )
    lib = ctypes.CDLL(str(args.spark / "native/libspark.so"))
    for name in ("spark_start", "spark_stop", "spark_step_pop", "spark_step_push"):
        fn = getattr(lib, name)
        fn.argtypes = [ctypes.c_uint64] if name == "spark_step_push" else []
        fn.restype = ctypes.c_int32
    os.environ["SPARK_TRACE"] = str(folder / "trace.jsonl")
    os.environ["SPARK_MEMCPY"] = "1"
    data = Dataset(d, "train", 128, pilot=False)
    order = train.order_for_epoch(len(data), 42, 1)[: 80 * 128].reshape(-1, 128)
    model = train.build_model(128, 42)
    cfg.update(
        initial_sha256=digest(model.state_dict()),
        manifest_sha256=data.manifest_sha256,
        order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
        prefix_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
    )
    batch = train.Batch(
        model, 128, 128, ember.optim.SGD(model.parameters(), lr=LR), graph=True
    )
    rows = []
    with (folder / "gpu.jsonl").open("x") as gpu:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(args.spark / "telemetry/sample.py"),
                "--interval",
                "0.1",
                "--count",
                "0",
            ],
            stdout=gpu,
        )
        try:
            for idx in order[:48]:
                batch(*data.batch(idx))
            check(lib.spark_start())
            cfg["begin"] = time.time()
            try:
                for i, idx in enumerate(order[48:], 49):
                    t = time.perf_counter_ns()
                    x, y = data.batch(idx)
                    load_ns = time.perf_counter_ns() - t
                    check(lib.spark_step_push(i))
                    try:
                        begin = timestamp(lib)
                        t = time.perf_counter_ns()
                        loss, pred = batch(x, y)
                        call_ns = time.perf_counter_ns() - t
                        end = timestamp(lib)
                    finally:
                        check(lib.spark_step_pop())
                    rows.append(
                        dict(
                            step=i,
                            loss=loss,
                            correct=int((pred == y).sum()),
                            load_ns=load_ns,
                            call_ns=call_ns,
                            cupti_start_ns=begin,
                            cupti_end_ns=end,
                        )
                    )
            finally:
                cfg["end"] = time.time()
                check(lib.spark_stop())
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    (folder / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    if not (folder / "gpu.jsonl").stat().st_size:
        raise RuntimeError("No telemetry samples")
    print(
        folder,
        cfg["extension_sha256"],
        (folder / "trace.jsonl").read_text().splitlines()[-1],
    )


if __name__ == "__main__":
    main()
