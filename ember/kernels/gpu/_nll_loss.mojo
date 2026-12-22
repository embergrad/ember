"""Negative log-likelihood rows, shared by the CPU and GPU paths."""

from max.gpu import block_idx, thread_idx

from ember.kernels.gpu.elementwise import GpuPointer
from ember.kernels.gpu.train import _ROWS_PER_BLOCK, _store_class_row


@always_inline
def _nll_row[
    d: DType, //, lanes: Int
](
    x: Pointer[Scalar[d], _],
    weights: Pointer[Float32, _],
    grad: MutPointer[Float32, _],
    stats: MutPointer[Float32, _],
    r: Int,
    cols: Int,
    lane: Int,
    label: Int,
    ignored: Bool,
    weighted: Bool,
    reduced: Bool,
):
    var active = not ignored and label >= 0 and label < cols
    var w = Float32(0)
    if active:
        w = weights.unsafe_load(label) if weighted else Float32(1)
    var base = r * cols
    # Unreduced backward uses this buffer directly, including on replay.
    for j in range(lane, cols, lanes):
        grad.unsafe_store(base + j, -w if active and j == label else Float32(0))
    if lane == 0:
        var loss = Float32(0)
        if active:
            loss = -w * Float32(x.unsafe_load(base + label))
        _store_class_row(
            stats, r, reduced, loss, 0, w, not active and not ignored, 0
        )


def _nll_rows_kernel[
    d: DType, index: DType
](
    x: GpuPointer[d],
    labels: GpuPointer[index],
    weights: GpuPointer[DType.float32],
    grad: GpuPointer[DType.float32],
    stats: GpuPointer[DType.float32],
    rows: Int64,
    cols: Int64,
    ignore: Int64,
    has_ignore: Int32,
    weighted: Int32,
    reduced: Int32,
):
    var r = Int(block_idx.x) * _ROWS_PER_BLOCK + Int(thread_idx.x) // 32
    if r < Int(rows):
        var label = Int64(labels.unsafe_load(r))
        _nll_row[32](
            x,
            weights,
            grad,
            stats,
            r,
            Int(cols),
            Int(thread_idx.x) % 32,
            Int(label),
            has_ignore != 0 and label == ignore,
            weighted != 0,
            reduced != 0,
        )
