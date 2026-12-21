"""Rebuild the README chart: uv run python benchmarks/matmul/plot_rtx_5060_ti.py

The CSV holds the mean GFLOP/s column (not the best row) for each series
from two `make bench-gpu` sweeps. Both had a median SM clock of 2,812 MHz
at >=90% GPU utilization. See the README for the dense TF32 assumption.
"""

import csv
from pathlib import Path

SOURCE = Path(__file__).with_name("rtx-5060-ti.csv")
PEAK = round(4608 * 2 * 2.812, -2)  # GFLOP/s at the measured clock
SERIES = [("Ember", "#b74410"), ("PyTorch", "#1263ac")]
INK = "#1b2a3b"


def chart():
    with SOURCE.open(newline="") as f:
        rows = {(int(r["sweep"]), int(r["size"])): r for r in csv.DictReader(f)}
    sizes = sorted({n for _, n in rows})
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="432" viewBox="0 0 1000 432" role="img" aria-labelledby="title desc">',
        '<title id="title">Square matrix multiplication on the GeForce RTX 5060 Ti</title>',
        f'<desc id="desc">Ember and PyTorch throughput in GFLOP/s on the left and percentage of the {PEAK:,.0f} GFLOP/s estimated peak at the measured clock on the right for FP32 and TF32. Shading spans both sweeps.</desc>',
        '<rect width="1000" height="432" rx="12" fill="#fff"/>',
        f'<g font-family="DejaVu Sans, Arial, sans-serif" fill="{INK}">',
    ]

    def text(x, y, value, size=15, anchor="start", weight=400, fill="#445466"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{value}</text>'
        )

    text(20, 37, "GeForce RTX 5060 Ti", 21, weight=700, fill=INK)
    text(305, 36, f"100% ≈ {PEAK:,.0f} GFLOP/s", 17)
    for i, (name, color) in enumerate(SERIES):
        legend = 690 + i * 144
        dash = ' stroke-dasharray="8 4"' if name == "PyTorch" else ""
        svg.append(
            f'<path d="M{legend} 30 h38" stroke="{color}" stroke-width="3.5"{dash}/>'
        )
        text(legend + 47, 36, name, 18, weight=700, fill=color)

    def y(rate):
        return 330 - 224 * rate / PEAK

    for left, precision in [(96, "FP32"), (596, "TF32")]:

        def x(n):
            return left + 330 * (n - 200) / 3800

        text(left + 165, 83, precision, 20, "middle", 700, INK)
        text(left - 10, 83, "GFLOP/s", 15, "end", 700)
        text(left + 340, 83, "Peak", weight=700)
        for percent in range(0, 101, 25):
            rate = PEAK * percent // 100
            tick = round(y(rate))
            color = "#d9e1e8" if percent else "#8d9cab"
            svg.append(f'<path d="M{left} {tick} h330" stroke="{color}"/>')
            text(left - 10, tick + 5, f"{rate:,.0f}", 15, "end")
            text(left + 340, tick + 5, f"{percent}%")
        for n in (200, 1000, 2000, 3000, 4000):
            text(round(x(n), 1), 356, f"{n:,}", 15, "middle")

        lines = []
        for name, color in SERIES:
            dash = ' stroke-dasharray="7 4"' if name == "PyTorch" else ""
            key = f"{name}_{precision}".lower()
            first, second, mean = [], [], []
            for n in sizes:
                a, b = int(rows[1, n][key]), int(rows[2, n][key])
                first.append(f"{x(n):.1f},{y(a):.2f}")
                second.append(f"{x(n):.1f},{y(b):.2f}")
                mean.append(f"{x(n):.1f},{y((a + b) / 2):.2f}")
            band = " ".join(first + second[::-1])
            svg.append(f'<polygon fill="{color}" opacity="0.13" points="{band}"/>')
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.8" '
                f'stroke-linejoin="round"{dash} points="{" ".join(mean)}"/>'
            )
        svg.extend(lines)
    text(500, 390, "Matrix side length", 17, "middle", 700, INK)
    text(
        500,
        416,
        "Lines show the mean of two sweeps. Shading shows the range.",
        15,
        "middle",
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    SOURCE.with_suffix(".svg").write_text(chart())
