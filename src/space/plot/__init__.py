"""The stack's weights, drawn.

The plots read the same collected data (:class:`WeightStack`), so they
cannot disagree about what the stack is doing -- they only differ in how
the picture is arranged.

The algebra behind them
-----------------------
One op computes, per batch element and pixel::

    out[o] = sum_k sum_t  W[t, o, k] * term[t, k]   +   scale[o] * offset

``t`` is the *term* axis -- the vocabulary -- ``o`` the out-channel and
``k`` the in-channel.  The matrix is laid out **outputs first, inputs
second**, the way a linear layer's weight reads, so nothing has to be
permuted to use it.

The constant ``1`` is the affine: its *value* is the affine's shift and
its *weight* is the affine's scale, so it joins the same sum as
everything else.  It travels beside the ops' matrices -- as ``scales`` and
``offsets`` -- rather than in them: the constant has no input channel, and
it belongs to the *layer* (every op carries its own affine), not to a term.

Read the sum the other way round and it is a plain matrix product::

    out[o] = sum_k  A[k, t] * B[t, o, k]

with ``A = term^T`` (the values, ``chan_in x n_terms``) and ``B = W`` (the
weights, ``n_terms x chan_out x chan_in``).  The term axis is the
*contracted* one and the in-channel axis survives -- so the picture that
looks like matrix multiplication has the terms running across and the
channels running down.

The layout
----------
The modules here are one job each:

``data``     what the plots read -- the collected weights.
``style``    how they look -- the shared colour scale, the fonts.
``cells``    the drawing primitives -- a matrix cell, a value cell, a
             boxed label.
``matmul``   the stack as a chain of matrix multiplications.
``flow``     the stack as a left-to-right pipeline, in depth.
``projection`` the whole stack as one table.

The first two draw the same axes the same way round: the **terms run
down** the page and the **channels run across** it.  The constant ``1``
is one more term of the sum, so it is the bottom row of every block --
named in the same gutter as the others.
"""

from .data import WeightStack, collect_weights
from .flow import plot_weight_flow
from .matmul import plot_weight_matmul
from .projection import plot_weight_projection

__all__ = [
    "WeightStack",
    "collect_weights",
    "plot_weight_matmul",
    "plot_weight_flow",
    "plot_weight_projection",
]
