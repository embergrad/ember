"""Eager controls for mapping OI-20 pooling work to the recorded full step."""

import argparse
import json
from pathlib import Path

import torch_train
import train
from loader import Dataset
from profile_steps import check, collector, timestamp
from torch_train import SEED, BATCH, SIZE, LR, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("ember", "torch"), required=True)
    p.add_argument("--size", type=int, choices=(80, 128), required=True)
    p.add_argument("--root", type=Path, default=train.ROOT)
    p.add_argument("--spark-lib", type=Path, required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    args = p.parse_args()
    folder = args.run_dir
    folder.mkdir(parents=True)
    info, initial = torch_train.read_initial(args.init)
    n = args.size
    data = Dataset(args.root, "train", SIZE, pilot=False)
    order = train.order_for_epoch(len(data), SEED, 1)
    # Reproduce the full-size window or use 80 distinct tail-size batches,
    # with the last slice matching the actual final 80 indices of epoch 1.
    batches = (order[: 80 * n] if n == BATCH else order[-80 * n :]).reshape(80, n)
    lr = train.batch_lr(LR, n, BATCH)
    if args.backend == "ember":
        import ember

        model = train.build_model(SIZE, SEED)
        params = model
        step = train.Batch(model, SIZE, n, ember.optim.SGD(model.parameters(), lr=lr))
        version = ember.__version__
    else:
        import torch

        torch.manual_seed(SEED)
        torch.backends.cudnn.allow_tf32 = False
        model, params = torch_train.make_model(initial)
        model.to(memory_format=torch.channels_last)
        step = torch_train.Batch(model, n, True, "eager", channels_last=True)
        version = str(torch.__version__)
    if digest(params.state_dict()) != info["sha256"]:
        raise RuntimeError("Initial state mismatch")
    lib = collector(args.spark_lib, args.backend, folder / "trace.jsonl")
    for idx in batches[:48]:
        step(*data.batch(idx))
    config = dict(
        backend=args.backend,
        version=version,
        batch_size=n,
        lr=lr,
        mode="eager",
        initial_sha256=info["sha256"],
        manifest_sha256=data.manifest_sha256,
        warm_sha256=digest(params.state_dict()),
        warmup=48,
        steps=32,
    )
    records = []
    check(lib.spark_start())
    try:
        for i, indices in enumerate(batches[48:], 49):
            x, y = data.batch(indices)
            check(lib.spark_step_push(i))
            try:
                begin = timestamp(lib)
                loss, pred = step(x, y)
                end = timestamp(lib)
            finally:
                check(lib.spark_step_pop())
            records.append(
                dict(
                    step=i,
                    cupti_start_ns=begin,
                    cupti_end_ns=end,
                    loss=loss,
                    correct=int((pred == y).sum()),
                )
            )
    finally:
        check(lib.spark_stop())
    config["final_sha256"] = digest(params.state_dict())
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with (folder / "steps.jsonl").open("x") as f:
        for row in records:
            print(json.dumps(row), file=f)
    print(folder, (folder / "trace.jsonl").read_text().splitlines()[-1])


if __name__ == "__main__":
    main()
