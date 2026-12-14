from ember import Device, Tensor, gpu_count
from test.utils.test_results import TensorTestResults

comptime T = Tensor[DType.float32]


def _nested(device: Device) raises -> T:
    var host = T(4, 6)
    for i in range(24):
        host.store(i, Float32(i))
    var owner = host.to(device)
    return owner.slice(1, 1, 3, 5).slice(1, 1, 2, 4)


def _check(mut results: TensorTestResults, device: Device) raises:
    var rect = _nested(device)
    var perm = rect.permute([-1, 0]).unsqueeze(-2)
    results.assert_close(Float64(perm.storage_offset()), 14, "permuted offset")
    results.assert_close(Float64(Int(perm.shape() == [4, 1, 2])), 1, "insert")
    var axes = perm.squeeze(1)
    results.assert_close(Float64(Int(axes.shape() == [4, 2])), 1, "remove")
    var scalar = T([1, 1], 3).to(device).squeeze()
    results.assert_close(Float64(scalar.rank()), 0, "squeeze to scalar")
    var dense = perm.contiguous().cpu()
    var transposed = rect.transpose(0, 1).cpu()
    for i in range(8):
        var want = Float64(14 + i // 2 + 6 * (i % 2))
        results.assert_close(Float64(dense.load(i)), want, "permuted read")
        results.assert_close(Float64(transposed.load(i)), want, "transpose")
    var dest = T.zeros([2, 4], device)
    var scatter = dest.permute([1, 0]).unsqueeze(1)
    scatter.copy_from(perm)
    results.assert_close(Float64(dest.cpu().load(5)), 21, "strided scatter")
    var src = T([4, 2], 7)
    axes.copy_from(src)
    results.assert_close(Float64(rect.clone().cpu().load(6)), 7, "view writes")
    rect.copy_from(dest)
    var high = perm^
    for _ in range(7):
        high = high.unsqueeze(0)
    results.assert_close(Float64(high.clone().cpu().load(3)), 21, "high rank")
    results.assert_close(Float64(rect.storage_offset()), 14, "nested offset")
    var empty = rect.slice(2, 4, 0, 0).contiguous()
    results.assert_close(Float64(empty.storage_offset()), 14, "empty offset")
    var packed = rect.contiguous()
    results.assert_close(Float64(packed.storage_offset()), 0, "new buffer")
    var row = rect.slice(1, 0, 1, 4).contiguous()
    results.assert_close(Float64(row.storage_offset()), 20, "row offset")
    var shaped = row.view([2, 2])
    results.assert_close(Float64(shaped.storage_offset()), 20, "view offset")
    var independent = shaped.reshape([4])
    shaped.fill(99)
    results.assert_close(
        Float64(independent.cpu().load(0)), 20, "reshape owns storage"
    )
    var saved = packed.cpu()
    results.assert_close(Float64(saved.load(4)), 20, "packed copy independent")
    var changed = rect.clone().cpu()
    results.assert_close(Float64(changed.load(4)), 99, "row shares storage")

    var host = T(4, 6)
    for i in range(24):
        host.store(i, Float32(i))
    var base = host.to(device)
    var left = base.slice(0, 0, 3, 2)
    var below = base.slice(1, 0, 3, 2)
    var rejected = False
    try:
        below.copy_from(left)
    except:
        rejected = True
    results.assert_close(Float64(Int(rejected)), 1, "overlap across rows")
    rejected = False
    try:
        left.copy_from(below)
    except:
        rejected = True
    results.assert_close(Float64(Int(rejected)), 1, "overlap in reverse")
    var unchanged = base.cpu()
    for i in range(24):
        results.assert_close(
            Float64(unchanged.load(i)), Float64(i), "atomic rejection"
        )

    # Interleaved ranges are disjoint even though their bounding boxes overlap.
    var right = base.slice(0, 3, 3, 2)
    right.copy_from(left)
    right.copy_from(base.slice(0, 3, 3, 2))
    var out = T(3, 2)
    out.copy_from(right)
    for i in range(6):
        results.assert_close(
            Float64(out.load(i)), Float64(6 * (i // 2) + i % 2), "disjoint rows"
        )
    var column = base.slice(0, 5, 3, 1)
    column.copy_from(T([3, 1], 42))
    var copied = base.cpu()
    for i in range(3):
        results.assert_close(Float64(copied.load(6 * i + 5)), 42, "column")
        results.assert_close(
            Float64(copied.load(6 * i + 2)), Float64(6 * i + 2), "gap"
        )


def storage_test() raises:
    var results = TensorTestResults()
    var owner = T(2, 2)
    var raw = T.unsafe_from_pointer(owner.unsafe_ptr(), (2, 2))
    var rejected = False
    try:
        _ = raw.storage_offset()
    except:
        rejected = True
    results.assert_close(Float64(Int(rejected)), 1, "untracked pointer")
    _check(results, Device.cpu())
    if gpu_count() > 0:
        _check(results, Device.gpu())
    results.print_summary()
    if results.failed:
        raise Error("storage checks failed")
