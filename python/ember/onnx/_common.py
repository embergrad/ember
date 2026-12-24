"""The ONNX dependency is optional even when importing ember.onnx."""

MIN_OPSET = 18
OPSET = 20
IR_VERSION = 9


def require_onnx():
    try:
        import onnx
    except ModuleNotFoundError as error:
        if error.name != "onnx":
            raise
        raise ImportError("Install 'ember-mojo[onnx]' for ONNX support") from error
    return onnx
