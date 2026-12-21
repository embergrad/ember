"""Optimizers that update parameters from their gradients.
"""

from std.utils import Variant

from .optimizer import Optimizer
from .sgd import SGD
from .adam import Adam, AdamW
from .rmsprop import RMSprop
from .adagrad import Adagrad
from .lr_scheduler import StepLR
from .lr_decay import MultiStepLR, ExponentialLR
from .lr_linear import LinearLR
from .lr_cosine import CosineAnnealingLR
from .lr_lambda import LambdaLR
from .lr_plateau import ReduceLROnPlateau
from .lr_sequential import SequentialLR
from .lr_restarts import CosineAnnealingWarmRestarts
from .lr_onecycle import OneCycleLR
from .lr_state import SchedulerState
from .state import (
    AdagradGroup,
    AdamGroup,
    OptimizerState,
    RMSpropGroup,
    SGDGroup,
)


comptime LRScheduler = Variant[
    StepLR,
    MultiStepLR,
    ExponentialLR,
    LinearLR,
    CosineAnnealingLR,
    LambdaLR,
    CosineAnnealingWarmRestarts,
]
"""An owned child of SequentialLR. Only epoch schedules (kinds 1–6 and 9)
belong here. Plateau needs a metric, OneCycle owns the update budget and
SequentialLR cannot itself be nested.
"""
