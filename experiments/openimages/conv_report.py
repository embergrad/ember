"""Reconcile OI-20 convolution launches against eager labels and pool boundaries."""

import argparse
from pathlib import Path

import numpy as np

from pool_report import read, region


def report(path, backend, mode, batch):
    cfg, groups = read(path)
    if (cfg["backend"], cfg["mode"], cfg["batch_size"]) != (backend, mode, batch):
        raise ValueError(f"Unexpected run {path}")
    compiled = mode == "reduce-overhead"
    if compiled and cfg["layout"] != "cl":
        raise ValueError("Expected channels-last")
    ember = backend == "ember"
    times, signatures = [], set()
    for rows in groups:
        sample, signature = [], []
        for layer, pool in enumerate(region(rows, backend, compiled)):
            # The first kernel after threshold backward begins this layer's
            # convolution gradients. Walk the expected library sequence.
            cursor = pool[-1] + 1

            def measure(start, symbols, op):
                end = start + len(symbols)
                kernels = rows[start:end]
                for i, (k, symbol) in enumerate(zip(kernels, symbols, strict=True)):
                    if symbol not in k["name"] or (ember and k["operation"] != op):
                        raise ValueError(
                            f"{path} unexpected kernel {start + i}: {k['name']}"
                        )
                    signature.append(k["name"])
                return sum(k["duration_ns"] for k in kernels)

            def take(*symbols):
                nonlocal cursor
                result = measure(
                    cursor,
                    symbols,
                    "graph_replay" if mode == "graph" else "conv2d_backward",
                )
                cursor += len(symbols)
                return result

            dx = 0
            if ember:
                symbols = ["conv_tensor" if layer else "gemm__gemm"]
                if layer:
                    dx = take("conv_tensor", "conv_tensor")
                    dw = take("conv_tensor", "gemm__add_")
                else:
                    dw = take("conv__weig", "conv__sum_")
                db = take("reduce__ch", "reduce__ch")
            else:
                symbols = ["xmma_fprop"]
                if compiled:
                    db = take(
                        "red_fused_convolution_backward",
                        "red_fused__to_copy_convolution_backward",
                    )
                else:
                    symbols.append("CUDAFunctor_add")
                if layer:
                    dx = take("xmma_dgrad")
                dw = take("memset") if compiled else 0
                if not layer:
                    dw += take("nhwcAddPaddingKernel")
                    if compiled:
                        dw += take("memset")
                if layer == 1:
                    dw += take("xmma_wgrad", "xmma_wgrad")
                else:
                    dw += take("ImplicitGemmConvolution", "ReduceSplitK")
                if not layer:
                    dw += take("nhwcAddPaddingKernel")
                if not compiled:
                    db = take("reduce_kernel")
            start = pool[0] - len(symbols)
            forward = measure(
                start, symbols, "graph_replay" if mode == "graph" else "conv2d"
            )
            activation_pool = sum(rows[i]["duration_ns"] for i in pool[:2])
            sample.append([forward, forward + activation_pool, dx, dw, db])
        signatures.add(tuple(signature))
        times.append(sample)
    (signature,) = signatures
    ms = np.array(times) * 1e-6
    print(path.name, "mean ms per stage: fwd, fwd through pool, dx, dw, db")
    print(ms.mean(axis=0).round(5))
    print("sum", ms.sum(axis=1).mean(axis=0).round(5))
    return cfg, signature, ms[:, :, 1:].sum(axis=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("ember_graph", "torch_cl", "ember_eager", "ember_tail", "torch_tail"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    runs = [
        report(args.ember_graph, "ember", "graph", 128),
        report(args.torch_cl, "torch", "reduce-overhead", 128),
        report(args.ember_eager, "ember", "eager", 128),
        report(args.ember_tail, "ember", "eager", 80),
        report(args.torch_tail, "torch", "eager", 80),
    ]
    for key in ["initial_sha256", "manifest_sha256"]:
        if len({c[key] for c, _, _ in runs}) != 1:
            raise ValueError(f"Mismatched {key}")
    if (
        runs[0][1] != runs[2][1]
        or runs[0][0]["final_sha256"] != runs[2][0]["final_sha256"]
    ):
        raise ValueError("Ember eager and graph mapping mismatch")
    if runs[0][0]["prefix_sha256"] != runs[1][0]["prefix_sha256"]:
        raise ValueError("Full batch order mismatch")
    for left, right in [(0, 1), (3, 4)]:
        delta = runs[right][2] - runs[left][2]
        print("Torch minus Ember ms by stage", delta.mean(axis=0).round(5))
        print(
            "total delta mean, p10/50/90",
            delta.sum(axis=1).mean(),
            np.percentile(delta.sum(axis=1), [10, 50, 90]),
        )


if __name__ == "__main__":
    main()
