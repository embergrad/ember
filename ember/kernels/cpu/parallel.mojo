"""Run a vectorized loop body on all cores."""

from std.algorithm import vectorize
from std.ffi import _Global, external_call
from std.sys import num_physical_cores
from max.algorithm import parallelize as _parallelize


def _no_owner() -> UInt:
    return 0


comptime _POOL_OWNER = _Global["ember_pool_owner", _no_owner]


def _pool_available() -> Bool:
    """A Python callback can occupy a worker while waiting on another
    thread. That thread must not enqueue work requiring the occupied worker.
    The binding sets the owner under the GIL before handing off the callback.

    Returns:
        Whether the current thread can submit work to the runtime.
    """
    try:
        var owner = _POOL_OWNER.get_or_create_ptr()[]
        return owner == 0 or owner == external_call["pthread_self", UInt]()
    except:
        return False


@always_inline
def parallelize[func: def(idx: Int) -> None, //](
    body: func, count: Int, workers: Int
):
    """Run independent tasks locally when another thread owns the pool.

    Parameters:
        func: Type of the task body.

    Args:
        body: Function to call for each index.
        count: Number of tasks.
        workers: Maximum number of workers to use.
    """
    if _pool_available():
        _parallelize(body, count, workers)
    else:
        for i in range(count):
            body(i)


comptime PARALLEL_GRAIN = 1 << 18
"""The smallest number of elements for one task.

Below this, the cost to start a task is larger than the work. A loop with
fewer elements runs on the calling thread.
"""


@always_inline
def parallel_vectorize[
    func: def[width: Int](idx: Int) -> None, //, simd_width: Int
](size: Int, closure: func):
    """Like `vectorize`, but split into contiguous chunks on all cores.

    `closure[w](i)` must handle the elements `i` to `i + w - 1` and must not
    depend on other elements, as for `vectorize`. Each chunk starts at a
    multiple of `4 * simd_width`, so aligned loads stay aligned.

    Parameters:
        func: The type of the loop body.
        simd_width: The SIMD width of the body.

    Args:
        size: The number of elements.
        closure: The loop body.
    """
    # Small loops, the common case, return before the core count is read.
    if size <= PARALLEL_GRAIN:
        vectorize[simd_width](size, closure)
        return
    var tasks = min(
        num_physical_cores(), (size + PARALLEL_GRAIN - 1) // PARALLEL_GRAIN
    )
    if tasks <= 1:
        vectorize[simd_width](size, closure)
        return
    comptime step = 4 * simd_width
    var chunk = ((size + tasks - 1) // tasks + step - 1) // step * step

    def task(t: Int) {imm closure, imm chunk, imm size}:
        var start = t * chunk
        var end = min(size, start + chunk)
        if start >= end:
            return

        def shifted[w: Int](i: Int) {imm closure, imm start}:
            closure[w](start + i)

        vectorize[simd_width](end - start, shifted)

    parallelize(task, tasks, tasks)


@always_inline
def parallel_for[
    func: def(idx: Int) -> None, //
](count: Int, work_per_item: Int, body: func):
    """Call `body(i)` for i in [0, count), split into contiguous chunks on
    all cores.

    Each call must be independent of the others. With fewer than
    `PARALLEL_GRAIN` elements of work in total, the loop runs on the calling
    thread.

    Parameters:
        func: The type of the loop body.

    Args:
        count: The number of calls.
        work_per_item: About how many elements one call reads or writes.
        body: The loop body.
    """
    var tasks = min(
        num_physical_cores(), count, (count * work_per_item) // PARALLEL_GRAIN
    )
    if tasks <= 1:
        for i in range(count):
            body(i)
        return
    var per_task = (count + tasks - 1) // tasks

    def task(t: Int) {imm body, imm per_task, imm count}:
        for i in range(t * per_task, min(count, (t + 1) * per_task)):
            body(i)

    parallelize(task, tasks, tasks)
