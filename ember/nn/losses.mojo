"""Callable losses with fixed options, over the functions on the tape.

Create a criterion beside the model and call it with the tape first. It has
no parameters. One criterion works on Float32 and BFloat16 tapes.
"""

from ember.autograd.binary_cross_entropy_with_logits import (
    binary_cross_entropy_with_logits,
)
from ember.autograd.cross_entropy import _check_smoothing, cross_entropy
from ember.autograd.huber_loss import _check_delta, huber_loss
from ember.autograd.kl_div import kl_div
from ember.autograd.l1_loss import l1_loss
from ember.autograd.mse import mse
from ember.autograd.tape import Tape, Value
from ember.nn.loss import _check_reduction, _class_weights
from ember.tensor import Tensor


struct CrossEntropyLoss(Movable):
    """Softmax cross-entropy with fixed options for repeated calls.

    Pass raw scores. The callable retains a view of the class weights, so
    in-place changes affect subsequent forwards.
    """

    var weight: Optional[Tensor[DType.float32]]
    """Shared, non-trainable class weights, or None for unit weights."""
    var ignore_index: Optional[Int]
    """The index omitted from both the loss and the mean divisor."""
    var reduction: String
    """One of `none`, `sum` or `mean`."""
    var label_smoothing: Float64
    """Fraction of uniform target mass, from 0 to 1."""

    def __init__(
        out self,
        *,
        weight: Optional[Tensor[DType.float32]] = None,
        ignore_index: Optional[Int] = None,
        reduction: String = "mean",
        label_smoothing: Float64 = 0.0,
    ) raises:
        """Set the options used by `cross_entropy` on each call.

        Args:
            weight: Contiguous class weights on the scores device.
            ignore_index: Omit matching labels. No label is ignored by default.
            reduction: `none` for rows, `sum`, or `mean` over target weights.
            label_smoothing: Fraction of uniform target mass, from 0 to 1.

        Raises:
            An error for an invalid reduction, smoothing or weight layout.
        """
        _check_reduction("CrossEntropyLoss", reduction)
        _check_smoothing("CrossEntropyLoss", label_smoothing)
        self.weight = _class_weights("CrossEntropyLoss", weight)
        self.ignore_index = ignore_index
        self.reduction = reduction.copy()
        self.label_smoothing = label_smoothing

    def __call__[
        dtype: DType, //
    ](
        self, mut tape: Tape[dtype], input: Value, target: List[Int]
    ) raises -> Value:
        """Compute `cross_entropy` with host labels outside capture.

        Parameters:
            dtype: The tape element type.

        Args:
            tape: The recording tape.
            input: Raw scores [batch, classes].
            target: One class index per row.

        Returns:
            The reduced loss or one loss per row.

        Raises:
            An error for invalid arguments or a host upload during capture.
        """
        return cross_entropy(
            tape,
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )

    def __call__[
        dtype: DType, index: DType, //
    ](
        self, mut tape: Tape[dtype], input: Value, target: Tensor[index]
    ) raises -> Value:
        """Compute `cross_entropy` with labels on the scores device.

        Parameters:
            dtype: The tape element type.
            index: Int32 or Int64.

        Args:
            tape: The recording tape.
            input: Raw scores [batch, classes].
            target: One class index per row.

        Returns:
            The reduced loss or one loss per row.

        Raises:
            An error for invalid shapes, devices or host labels.
        """
        return cross_entropy(
            tape,
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
            label_smoothing=self.label_smoothing,
        )


struct MSELoss(Movable):
    """Squared error with a fixed reduction for repeated calls."""

    var reduction: String
    """`none` for elementwise losses, `sum`, or `mean` over elements."""

    def __init__(
        out self,
        *,
        reduction: String = "mean",
    ) raises:
        """Set the options used by `mse` on each call.

        Args:
            reduction: `none` for elementwise losses, `sum`, or `mean` over elements.

        Raises:
            An error for an invalid option.
        """
        _check_reduction("MSELoss", reduction)
        self.reduction = reduction.copy()

    def __call__[
        dtype: DType, //
    ](self, mut tape: Tape[dtype], input: Value, target: Value) raises -> Value:
        """Compute `mse` with the stored options.

        Parameters:
            dtype: The tape element type.

        Args:
            tape: The recording tape.
            input: Nonempty predictions.
            target: Values of the same shape on the same device.

        Returns:
            A scalar or, for `none`, a value with the input shape.

        Raises:
            An error for invalid inputs.
        """
        return mse(
            tape,
            input,
            target,
            reduction=self.reduction,
        )


struct BCEWithLogitsLoss(Movable):
    """Binary cross-entropy on raw scores with a fixed reduction."""

    var reduction: String
    """`none` for elementwise losses, `sum`, or `mean` over elements."""

    def __init__(
        out self,
        *,
        reduction: String = "mean",
    ) raises:
        """Set the options used by `binary_cross_entropy_with_logits` on each call.

        Args:
            reduction: `none` for elementwise losses, `sum`, or `mean` over elements.

        Raises:
            An error for an invalid option.
        """
        _check_reduction("BCEWithLogitsLoss", reduction)
        self.reduction = reduction.copy()

    def __call__[
        dtype: DType, //
    ](self, mut tape: Tape[dtype], input: Value, target: Value) raises -> Value:
        """Compute `binary_cross_entropy_with_logits` with the stored options.

        Parameters:
            dtype: The tape element type.

        Args:
            tape: The recording tape.
            input: Nonempty contiguous logits of any shape.
            target: Probabilities of the same shape on the same device.

        Returns:
            A scalar or, for `none`, a value with the input shape.

        Raises:
            An error for invalid inputs.
        """
        return binary_cross_entropy_with_logits(
            tape,
            input,
            target,
            reduction=self.reduction,
        )


struct L1Loss(Movable):
    """Absolute error with a fixed reduction for repeated calls."""

    var reduction: String
    """`none` for elementwise losses, `sum`, or `mean` over elements."""

    def __init__(
        out self,
        *,
        reduction: String = "mean",
    ) raises:
        """Set the options used by `l1_loss` on each call.

        Args:
            reduction: `none` for elementwise losses, `sum`, or `mean` over elements.

        Raises:
            An error for an invalid option.
        """
        _check_reduction("L1Loss", reduction)
        self.reduction = reduction.copy()

    def __call__[
        dtype: DType, //
    ](self, mut tape: Tape[dtype], input: Value, target: Value) raises -> Value:
        """Compute `l1_loss` with the stored options.

        Parameters:
            dtype: The tape element type.

        Args:
            tape: The recording tape.
            input: Nonempty contiguous predictions.
            target: Values of the same shape on the same device.

        Returns:
            A scalar or, for `none`, a value with the input shape.

        Raises:
            An error for invalid inputs.
        """
        return l1_loss(
            tape,
            input,
            target,
            reduction=self.reduction,
        )


struct HuberLoss(Movable):
    """Huber loss with a fixed reduction and threshold."""

    var reduction: String
    """`none` for elementwise losses, `sum`, or `mean` over elements."""
    var delta: Float64
    """Maximum absolute slope, finite and positive in Float32."""

    def __init__(
        out self,
        *,
        reduction: String = "mean",
        delta: Float64 = 1.0,
    ) raises:
        """Set the options used by `huber_loss` on each call.

        Args:
            reduction: `none` for elementwise losses, `sum`, or `mean` over elements.
            delta: Maximum absolute slope, finite and positive in Float32.

        Raises:
            An error for an invalid option.
        """
        _check_reduction("HuberLoss", reduction)
        _check_delta("HuberLoss", delta)
        self.reduction = reduction.copy()
        self.delta = delta

    def __call__[
        dtype: DType, //
    ](self, mut tape: Tape[dtype], input: Value, target: Value) raises -> Value:
        """Compute `huber_loss` with the stored options.

        Parameters:
            dtype: The tape element type.

        Args:
            tape: The recording tape.
            input: Nonempty contiguous predictions.
            target: Values of the same shape on the same device.

        Returns:
            A scalar or, for `none`, a value with the input shape.

        Raises:
            An error for invalid inputs.
        """
        return huber_loss(
            tape,
            input,
            target,
            reduction=self.reduction,
            delta=self.delta,
        )


struct KLDivLoss(Movable):
    """KL divergence from the target to the input, with fixed options.

    Use `batchmean` for the mean divergence per row.
    """

    var reduction: String
    """`none`, `sum`, `mean` over elements, or `batchmean` over rows."""
    var log_target: Bool
    """Interpret target values as log-probabilities."""

    def __init__(
        out self,
        *,
        reduction: String = "mean",
        log_target: Bool = False,
    ) raises:
        """Set the options used by `kl_div` on each call.

        Args:
            reduction: `none`, `sum`, `mean` over elements, or `batchmean` over rows.
            log_target: Interpret target values as log-probabilities.

        Raises:
            An error for an invalid option.
        """
        _check_reduction("KLDivLoss", reduction, batchmean=True)
        self.reduction = reduction.copy()
        self.log_target = log_target

    def __call__[
        dtype: DType, //
    ](self, mut tape: Tape[dtype], input: Value, target: Value) raises -> Value:
        """Compute `kl_div` with the stored options.

        Parameters:
            dtype: The tape element type.

        Args:
            tape: The recording tape.
            input: Nonempty contiguous log-probabilities.
            target: Probabilities, or their logarithms with `log_target`.

        Returns:
            A scalar or, for `none`, a value with the input shape.

        Raises:
            An error for invalid inputs.
        """
        return kl_div(
            tape,
            input,
            target,
            reduction=self.reduction,
            log_target=self.log_target,
        )
