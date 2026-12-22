"""A callable negative log-likelihood loss."""

from ember.autograd.nll_loss import nll_loss
from ember.autograd.tape import Tape, Value
from ember.nn.loss import _check_reduction
from ember.tensor import Tensor


struct NLLLoss(Movable):
    """Negative log-likelihood with fixed options for repeated calls.

    Pass log-probabilities, not logits. The callable retains a view of
    the class weights, so in-place changes affect subsequent forwards.
    """

    var weight: Optional[Tensor[DType.float32]]
    """Shared, non-trainable class weights, or None for unit weights."""
    var ignore_index: Optional[Int]
    """The index omitted from both the loss and the mean divisor."""
    var reduction: String
    """One of `none`, `sum` or `mean`."""

    def __init__(
        out self,
        *,
        weight: Optional[Tensor[DType.float32]] = None,
        ignore_index: Optional[Int] = None,
        reduction: String = "mean",
    ) raises:
        """Set the options used by `nll_loss` on each call.

        Args:
            weight: Contiguous class weights on the input device.
            ignore_index: Omit matching labels. No label is ignored by default.
            reduction: `none` for rows, `sum`, or `mean` over target weights.

        Raises:
            An error for an invalid reduction or weight layout.
        """
        _check_reduction("NLLLoss", reduction)
        self.weight = None
        if weight:
            if (
                weight[].rank() != 1
                or not weight[].is_contiguous()
                or not weight[].size
            ):
                raise Error("NLLLoss: expected nonempty contiguous class weights")
            self.weight = weight[].view()
        self.ignore_index = ignore_index
        self.reduction = reduction.copy()

    def __call__[dtype: DType, //](
        self, mut tape: Tape[dtype], input: Value, target: List[Int]
    ) raises -> Value:
        """Compute `nll_loss` with host labels outside capture.

        Parameters:
            dtype: The tape element type.

        Args:
            tape: The recording tape.
            input: Log-probabilities [batch, classes].
            target: One class index per row.

        Returns:
            The reduced loss or one loss per row.

        Raises:
            An error for invalid arguments or a host upload during capture.
        """
        return nll_loss(
            tape,
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
        )

    def __call__[dtype: DType, index: DType, //](
        self, mut tape: Tape[dtype], input: Value, target: Tensor[index]
    ) raises -> Value:
        """Compute `nll_loss` with labels on the input device.

        Parameters:
            dtype: The tape element type.
            index: Int32 or Int64.

        Args:
            tape: The recording tape.
            input: Log-probabilities [batch, classes].
            target: One class index per row.

        Returns:
            The reduced loss or one loss per row.

        Raises:
            An error for invalid shapes, devices, options or host labels.
        """
        return nll_loss(
            tape,
            input,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
        )
