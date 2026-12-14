"""`gather_rows`: build a batch from chosen rows, converting the element type.

Datasets are often stored as bytes and trained on as floats. `gather_rows`
reads the rows of one batch, converts and normalizes them, and writes them
into a reused batch buffer, so the dataset stays in its small storage type.
"""

from std.sys import num_physical_cores

from ember.tensor import Tensor
from ember.kernels.cpu.elementwise import cast_affine
from ember.kernels.cpu.parallel import PARALLEL_GRAIN, parallelize


def gather_rows[
    dst_dtype: DType, src_dtype: DType, //
](
    mut dst: Tensor[dst_dtype],
    src: Tensor[src_dtype],
    rows: List[Int],
    *,
    scale: Scalar[dst_dtype] = 1,
    shift: Scalar[dst_dtype] = 0,
) raises:
    """Write dst[i, :] = src[rows[i], :] * scale + shift for each i.

    The values are converted to `dst_dtype` before `scale` and `shift`. For
    bytes `b` normalized with a mean and a standard deviation, use
    `scale = 1 / (255 * std)` and `shift = -mean / std`.

    Large batches are split over all cores.

    Parameters:
        dst_dtype: The element type of the batch.
        src_dtype: The element type of the dataset.

    Args:
        dst: The batch, [batch, columns], contiguous. Its first
            `len(rows)` rows are written.
        src: The dataset, [rows, columns], contiguous.
        rows: The dataset rows to read, in batch order.
        scale: The factor applied after the conversion.
        shift: The value added after scaling.

    Raises:
        An error if either tensor is on a GPU, has the wrong rank or is
        non-contiguous, the column counts differ, there are more rows than
        `dst` holds, or a row is out of range.
    """
    if dst.device().is_gpu() or src.device().is_gpu():
        raise Error("gather_rows: both tensors must be on the CPU")
    if dst.rank() != 2 or src.rank() != 2:
        raise Error("gather_rows: dst and src must be 2D")
    var cols = src.layout.shape[1]
    if dst.layout.shape[1] != cols:
        raise Error(
            "gather_rows: dst has ",
            dst.layout.shape[1],
            " columns, src has ",
            cols,
        )
    if (
        dst.layout.strides[1] != 1
        or dst.layout.strides[0] != cols
        or src.layout.strides[1] != 1
        or src.layout.strides[0] != cols
    ):
        raise Error("gather_rows: dst and src must be contiguous")
    var count = len(rows)
    if count > dst.layout.shape[0]:
        raise Error(
            "gather_rows: ",
            count,
            " rows do not fit into ",
            dst.layout.shape[0],
        )
    var n = src.layout.shape[0]
    for i in range(count):
        if rows[i] < 0 or rows[i] >= n:
            raise Error("gather_rows: row ", rows[i], " is out of range")

    var d = dst.unsafe_ptr()
    var s = src.unsafe_ptr()

    dst._mark_write()

    def copy_row(
        i: Int,
    ) {imm d, imm s, imm rows, imm cols, imm scale, imm shift}:
        cast_affine(
            d.unsafe_offset(i * cols),
            s.unsafe_offset(rows[i] * cols),
            scale,
            shift,
            cols,
        )

    var tasks = min(
        num_physical_cores(), count, (count * cols) // PARALLEL_GRAIN
    )
    if tasks <= 1:
        for i in range(count):
            copy_row(i)
        return
    var per_task = (count + tasks - 1) // tasks

    def task(t: Int) {imm copy_row, imm per_task, imm count}:
        for i in range(t * per_task, min(count, (t + 1) * per_task)):
            copy_row(i)

    parallelize(task, tasks, tasks)
