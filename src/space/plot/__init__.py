"""Weight figures sharing one data model and drawing primitives."""

from .data import WeightStack, collect_weights
from .flow import plot_weight_flow
from .matmul import plot_weight_matmul
from .projection import plot_weight_projection

__all__ = ["WeightStack", "collect_weights", "plot_weight_matmul", "plot_weight_flow", "plot_weight_projection"]
