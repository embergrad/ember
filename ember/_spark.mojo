"""Optional Spark operation ranges. Enable with -D EMBER_SPARK=1 and link libspark."""

from std.ffi import external_call
from std.sys.defines import get_defined_int

comptime ENABLED = get_defined_int["EMBER_SPARK", 0]() == 1

# Stable operation IDs shared with the Spark collector.
comptime MATMUL_INTO = 1
comptime RELU_INPLACE = 2
comptime GRAPH_REPLAY = 3
comptime BACKWARD = 5
comptime MSE = 6
comptime SGD_STEP = 7
comptime CONV2D = 8
comptime CONV2D_BACKWARD = 9
comptime MAX_POOL2D = 10
comptime MAX_POOL2D_BACKWARD = 11
comptime CLIP_GRAD_NORM = 12
comptime CLIP_GRAD_VALUE = 13
comptime ADAM_STEP = 14
comptime RMSPROP_STEP = 15
comptime ADAGRAD_STEP = 16


@always_inline
def push[operation: Int]() raises:
    comptime if ENABLED:
        if external_call["spark_push", Int32](UInt64(operation)) != 0:
            raise Error("Spark could not start operation ", operation)


@always_inline
def pop() raises:
    comptime if ENABLED:
        if external_call["spark_pop", Int32]() != 0:
            raise Error("Spark could not finish operation")
