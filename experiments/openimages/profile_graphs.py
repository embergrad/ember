"""Vary only CUDA graph boundaries around an Inductor-compiled OI-20 model."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import torch

import train
from loader import Dataset
from profile_steps import check, collector, timestamp
from torch_train import BATCH, LR, SEED, SIZE, digest, make_model, read_initial

MODES = ("single", "split", "eager_sgd")


def build(mode, initial):
    model, params = make_model(initial)
    model.to(memory_format=torch.channels_last)
    x = torch.zeros((BATCH, 3, SIZE, SIZE), device="cuda").contiguous(
        memory_format=torch.channels_last
    )
    y = torch.zeros(BATCH, device="cuda", dtype=torch.long)
    opt = torch.optim.SGD(model.parameters(), lr=LR)

    def forward(images, labels):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = model(images)
            loss = torch.nn.functional.cross_entropy(scores, labels)
        return loss, scores

    predict = torch.compile(
        forward, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            opt.zero_grad(set_to_none=True)
            predict(x, y)[0].backward()
            opt.step()
    stream.synchronize()
    opt.zero_grad(set_to_none=True)
    graphs = [torch.cuda.CUDAGraph()]
    with torch.cuda.graph(graphs[0], stream=stream):
        loss, scores = predict(x, y)
        if mode == "single":
            loss.backward()
            opt.step()
    if mode != "single":
        graphs.append(torch.cuda.CUDAGraph())
        with torch.cuda.graph(graphs[1], stream=stream):
            loss.backward()
            if mode == "split":
                opt.step()
    # Each mode owns its model, gradient storage and graph outputs. There
    # is no running state or momentum to restore in this workload.
    params.load_state_dict(initial)
    if (
        list(model.buffers())
        or opt.state
        or digest(params.state_dict()) != digest(initial)
    ):
        raise RuntimeError("Capture state mismatch")

    def run(images, labels):
        x.copy_(torch.from_numpy(images))
        y.copy_(torch.from_numpy(labels))
        before = now()
        for graph in graphs:
            graph.replay()
        if mode == "eager_sgd":
            opt.step()
        submit_ns = now() - before
        value, outputs = loss.item(), scores.detach().float().cpu().numpy()
        if not np.isfinite(value) or not np.isfinite(outputs).all():
            raise FloatingPointError(mode)
        return value, outputs.argmax(axis=1), submit_ns

    return run, params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=train.ROOT)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--spark-lib", type=Path)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    data = Dataset(args.root, "train", SIZE, pilot=False)
    info, initial = read_initial(args.init)
    steps = 32 if args.spark_lib else 240
    order = train.order_for_epoch(len(data), SEED, 1)[: (48 + steps) * BATCH].reshape(
        -1, BATCH
    )
    root = args.run_dir
    root.mkdir(parents=True)
    runners = {m: build(m, initial) for m in MODES}
    print("Capture complete", flush=True)
    lib = (
        collector(args.spark_lib, "torch", root / "trace.jsonl")
        if args.spark_lib
        else None
    )
    results = []
    permutations = list(itertools.permutations(MODES))
    for step, indices in enumerate(order, 1):
        images, labels = data.batch(indices)
        if step == 49:
            warm = {digest(p.state_dict()) for _, p in runners.values()}
            if len(warm) != 1 or info["sha256"] in warm:
                raise RuntimeError(f"Warmup parameter mismatch {warm}")
            if lib:
                check(lib.spark_start())
        predictions = set()
        for pos, mode in enumerate(permutations[(step - 1) % 6]):
            run, params = runners[mode]
            trace = lib and step > 48
            trace_id = step * 10 + MODES.index(mode) + 1
            if trace:
                check(lib.spark_step_push(trace_id))
                begin = timestamp(lib)
            start = now()
            loss, pred, submit_ns = run(images, labels)
            call_ns = now() - start
            if trace:
                end = timestamp(lib)
                check(lib.spark_step_pop())
            predictions.add((loss, pred.tobytes()))
            if step > 48:
                record = dict(
                    step=step,
                    mode=mode,
                    position=pos,
                    submit_ns=submit_ns,
                    call_ns=call_ns,
                    loss=loss,
                )
                if trace:
                    record.update(
                        trace_id=trace_id, cupti_start_ns=begin, cupti_end_ns=end
                    )
                results.append(record)
        if len(predictions) != 1:
            raise RuntimeError(f"Diverged at step {step}")
    if lib:
        check(lib.spark_stop())
    final = {digest(p.state_dict()) for _, p in runners.values()}
    if len(final) != 1 or final == warm:
        raise RuntimeError(f"Final parameter mismatch {final}")
    config = dict(
        version=str(torch.__version__),
        manifest_sha256=data.manifest_sha256,
        initial_sha256=info["sha256"],
        warm_sha256=warm.pop(),
        final_sha256=final.pop(),
        prefix_sha256=hashlib.sha256(order[:80].tobytes()).hexdigest(),
        steps=steps,
    )
    (root / "config.json").write_text(json.dumps(config, indent=2))
    (root / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    print(config)
    for mode in MODES:
        times = (
            np.array(
                [[r["submit_ns"], r["call_ns"]] for r in results if r["mode"] == mode]
            )
            / 1e6
        )
        print(mode, times.mean(axis=0), np.median(times, axis=0))


if __name__ == "__main__":
    main()
