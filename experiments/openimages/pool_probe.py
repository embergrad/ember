"""Diagnostic only: one BF16 write per input for disjoint 2x2 pool + ReLU."""

import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def direct(
    winner, nonpositive, dy, dx, C: tl.constexpr, W: tl.constexpr, PLANAR: tl.constexpr
):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    pixel = i // C
    c = i % C
    row = pixel // W
    col = pixel % W
    window = (row // 2) * (W // 2) + col // 2
    pooled = window * C + c
    offset = (row % 2) * 2 + col % 2
    if PLANAR:
        plane = (W // 2) * (W // 2)
        upstream = ((window // plane) * C + c) * plane + window % plane
    else:
        upstream = pooled
    keep = (tl.load(winner + pooled) == offset) & (tl.load(nonpositive + i) == 0)
    tl.store(dx + i, tl.where(keep, tl.load(dy + upstream), 0.0))


def probe(c, w):
    x = torch.randn(128, w, w, c, device="cuda", dtype=torch.bfloat16)
    x.requires_grad_()
    pooled, idx = torch.nn.functional.max_pool2d(
        x.permute(0, 3, 1, 2).relu(), 2, return_indices=True
    )
    dy = torch.randn_like(pooled)
    if c == 64:
        dy = dy.contiguous()
    pooled.backward(dy)
    winner = (
        (((idx // w) % 2) * 2 + idx % 2).permute(0, 2, 3, 1).contiguous().to(torch.int8)
    )
    mask = x.detach() <= 0
    dx = torch.empty_like(x)

    def run():
        direct[(x.numel() // 256,)](winner, mask, dy, dx, c, w, c == 64)

    run()
    torch.testing.assert_close(dx, x.grad, rtol=0, atol=0)
    for _ in range(10):
        run()
    pairs = []
    for _ in range(32):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        run()
        end.record()
        pairs.append((start, end))
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in pairs]
    print(
        c, w, "equal, mean/median ms", statistics.mean(times), statistics.median(times)
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    for shape in [(16, 128), (32, 64), (64, 32)]:
        probe(*shape)
