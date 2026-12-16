"""Loss ablations on the dense detector's existing encoded targets."""

from ember_model import detection_loss


def bce(logits, targets):
    """Stable binary cross-entropy, including the 0.5 derivative at zero."""
    magnitude = logits.abs()
    # Both terms are nonnegative for targets in {0, 1}. Avoid log(sigmoid)
    # saturation and use the symmetric derivative of abs at zero.
    return (
        (magnitude + logits) * 0.5 - logits * targets + ((-magnitude).exp() + 1).log()
    )


def axis_distance(a, b, delta):
    """Lengths of the intersection and covering interval along one axis."""
    far = (a + b) * 0.5 + delta.abs()
    larger = (a + b + (a - b).abs()) * 0.5
    outer = larger + (far - larger).relu()
    return (a + b - outer).relu(), outer


def diou(predicted, target, grid):
    """Distance IoU penalty for aligned cells in normalized image coordinates."""
    x, y, w, h = predicted.split(1, 1)
    tx, ty, tw, th = target.split(1, 1)
    dx, dy = (x - tx) / grid, (y - ty) / grid
    a, b = w * w, h * h
    c, d = tw * tw, th * th
    ix, ox = axis_distance(a, c, dx)
    iy, oy = axis_distance(b, d, dy)
    inter = ix * iy
    union = (a * b + c * d - inter).clamp(min=1e-6)
    diagonal = (ox * ox + oy * oy).clamp(min=1e-6)
    return 1 - inter / union + (dx * dx + dy * dy) / diagonal


def objective_loss(logits, targets, weights, objective, grid):
    if objective == "mse":
        return detection_loss(logits, targets, weights)
    if objective not in ("bce", "iou", "mse_iou"):
        raise ValueError("Unknown detector objective")
    predicted = logits[:, 1:5].sigmoid()
    target = targets[:, 1:5]
    if objective == "mse_iou":
        result = detection_loss(logits, targets, weights)
    else:
        obj = bce(logits[:, :1], targets[:, :1]) * weights[:, :1]
        classes = targets[:, 5:]
        # A positive cell has one target class and 19 negatives.
        cls = bce(logits[:, 5:], classes) * (classes * 0.9 + 0.1) * weights[:, 5:]
        delta = predicted - target
        boxes = (delta * delta) * weights[:, 1:5]
        result = obj.sum() + cls.sum() + boxes.sum()
    if objective in ("iou", "mse_iou"):
        # Box weights carry 5 / positives / batch. Keep the coordinate
        # loss and add a separate 2 × distance-IoU term on positives.
        score = diou(predicted, target, grid)
        result = result + (score * weights[:, 1:2]).sum() * 0.4
    return result
