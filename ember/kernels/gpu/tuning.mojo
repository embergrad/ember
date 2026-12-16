"""Host-side GPU dispatch policy. No device discovery in kernel loops."""

from std.ffi import _Global
from std.sys.defines import get_defined_int
from max.gpu.host import DeviceAttribute, DeviceContext
from ember.kernels.gpu._profiles import _Policy, _select

comptime _RGB_FORWARD = 0
comptime _RGB_WGRAD = 1
comptime _POOL_RELU = 2


@fieldwise_init
struct _Decision(ImplicitlyCopyable):
    var device: Int
    var op: Int
    var n: Int
    var c: Int
    var h: Int
    var w: Int
    var o: Int
    var flag: Bool
    var special: Bool
    var generic_us: Float64
    var special_us: Float64


def _decisions() -> List[_Decision]:
    return List[_Decision]()


comptime _DECISIONS = _Global["ember_gpu_choices", _decisions]
comptime _MAX_CHOICES = 64


def _lookup(
    ctx: DeviceContext,
    op: Int,
    n: Int,
    c: Int,
    h: Int,
    w: Int,
    o: Int,
    flag: Bool,
) raises -> Optional[_Decision]:
    var cache = _DECISIONS.get_or_create_ptr()
    if len(cache[]):
        var id = Int(ctx.id())
        for d in cache[]:
            if (
                d.device == id
                and d.op == op
                and d.n == n
                and d.c == c
                and d.h == h
                and d.w == w
                and d.o == o
                and d.flag == flag
            ):
                return d
    return None


def _selected(
    ctx: DeviceContext,
    op: Int,
    n: Int,
    c: Int,
    h: Int,
    w: Int,
    o: Int,
    flag: Bool,
    default: Bool,
) raises -> Bool:
    # Call only on eligible new shapes, after static profile and build guards.
    var decision = _lookup(ctx, op, n, c, h, w, o, flag)
    if decision:
        return decision.value().special
    return default


@fieldwise_init
struct _DevicePolicy(ImplicitlyCopyable):
    var sms: Int
    var block_bytes: Int
    var settings: _Policy


def _detect(ctx: DeviceContext) raises -> _DevicePolicy:
    var sms = Int(ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT))
    var sm = 10 * Int(
        ctx.get_attribute(DeviceAttribute.COMPUTE_CAPABILITY_MAJOR)
    ) + Int(ctx.get_attribute(DeviceAttribute.COMPUTE_CAPABILITY_MINOR))
    var limit = Int(
        ctx.get_attribute(DeviceAttribute.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
    )
    var settings = _select(String(ctx.name()), sm, sms)
    comptime if get_defined_int["EMBER_DISABLE_RGB3_FORWARD", 0]() == 1:
        settings.rgb3_forward = 0
    comptime if get_defined_int["EMBER_DISABLE_RGB3_WGRAD", 0]() == 1:
        settings.rgb3_wgrad = 0
    comptime if get_defined_int["EMBER_DISABLE_POOL2_RELU_BACKWARD", 0]() == 1:
        settings.pool2_relu_backward = 0
    return _DevicePolicy(sms, limit, settings)


def _empty() -> List[Optional[_DevicePolicy]]:
    return List[Optional[_DevicePolicy]]()


comptime _CACHE = _Global["ember_gpu_policies", _empty]


def _register(ctx: DeviceContext) raises:
    # Called once when Ember creates a device context, before graph capture.
    var i = Int(ctx.id())
    var cache = _CACHE.get_or_create_ptr()
    while len(cache[]) <= i:
        cache[].append(None)
    cache[][i] = _detect(ctx)


@always_inline
def _policy(ctx: DeviceContext) raises -> _DevicePolicy:
    var i = Int(ctx.id())
    var cache = _CACHE.get_or_create_ptr()
    if i < len(cache[]) and cache[][i]:
        return cache[][i].value()
    # Direct users of the raw kernel API may supply their own context.
    return _detect(ctx)
