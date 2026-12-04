"""The mux: how an op mixes its terms into its value.

A mux holds a weight matrix whose term axis trails, matching the trailing
term axis of ``working_set``::

    W : (C_out, C_in, n_terms)              non-spatial
    W : (C_out, C_in, n_terms, *spatial)    spatial

The op's value is one einsum, no permutes::

    out[b, c_out, *spatial] = sum_t sum_k W[c_out, k, t] * term[b, k, *spatial, t]

For ``C_out == C_in == 1`` this is the scalar ``sum_t W[t] * term[t]`` --
not a special case, the same contraction with a ``(1, 1, n)`` matrix.

Shape conventions and the reasoning behind them: ``space/param/doc.md``.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from space.util import eps
from space.report import MuxReport, select_channels

from .mag import mag, mag_field

__all__ = [
    "Mux",
    "TernaryMuxV4",
    "TernaryMuxV4Spatial",
    "ReadoutMux",
    "SpatialReadoutMux",
    "spatial_shape",
]


def spatial_shape(grid):
    """The spatial part of a grid: everything after the batch and channel."""
    g = tuple(grid)
    if len(g) >= 3:
        return g[2:]
    return g[1:]


# old private name, kept because other modules import it
_spatial_shape = spatial_shape


class Mux:
    """The channel geometry and the matrix layout shared by every mux."""

    SPATIAL = False

    def _init_geometry(self):
        # the op's grid is self.shape ([B, C, H, W] or [B, W]); slot 1 is chan
        self.chan = self.shape[1] if len(self.shape) >= 3 else 1
        self.spatial_shape = spatial_shape(self.shape)

    @property
    def weight_shape(self):
        """``(C_out, C_in, n_terms)`` (``+ *spatial`` for a spatial mux)."""
        base = (self.chan, self.chan, self.n)
        if self.SPATIAL:
            return (*base, *self.spatial_shape)
        return base

    def _init_matrix(self, value=0.0001):
        sign_rand = torch.randn(self.weight_shape)
        sign_rand = (torch.abs(sign_rand) + 1e-8) * torch.sign(sign_rand)
        return nn.Parameter(sign_rand * value)

    def weight_tensor(self) -> torch.Tensor:
        """The weight matrix as a plain tensor, ``(C_out, C_in, n_terms)``."""
        return self.weights.detach()

    def _report_weights(self):
        """The matrix term-first, ``(n_terms, C_out, C_in, *spatial)``.

        The report picks live terms, so it wants the term axis leading; this
        is the one permute, at the boundary between storage and reporting.
        """
        # (C_out, C_in, n, *spatial) -> (n, C_out, C_in, *spatial)
        return self.weights.detach().movedim(2, 0)


class TernaryMuxV4(Mux, nn.Module):
    """A signed weight mux: the matrix is the mixing coefficient."""

    def __init__(self):
        self._init_geometry()
        self.weights = self._init_matrix(0.001)

    def term_entropy(self, p):
        flat = p.reshape(p.shape[0], -1)
        return -(flat * torch.log(flat + eps)).sum() / (math.log(p.shape[0] + eps) * flat.shape[1])

    def p(self, working_set, temp=1.0):
        # liveness of each term: (n,) for a plain mux, (n, *spatial) for a spatial one
        field = mag_field(working_set) if self.SPATIAL else None
        m = field if field is not None else mag(working_set)
        self._cached_alive = (m > 1e-10).detach()
        q = self.weights
        return q, q, 0.0

    def channel_report(self, *args, **kwargs):
        # report the matrix term-first; alive already leads with the term axis
        ids, ww, mask = select_channels(self._report_weights(), self._cached_alive)
        return MuxReport(ids=ids, weights=ww, hard_weights=ww, mask=mask, label=__class__.__name__)


class TernaryMuxV4Spatial(TernaryMuxV4):
    """Like :class:`TernaryMuxV4`, but the weights vary over space."""

    SPATIAL = True


class ReadoutMux(nn.Module):
    """The read-out: a plain linear over the stack's channels.

    ``weights : (C_out, C_in)`` -- out-first, so the forward is ``W @ x``.
    No term axis: the read-out mixes the stack's channels, not the
    vocabulary's terms.
    """

    SPATIAL = False

    def __init__(self, chan, grid, chan_out=1):
        super().__init__()
        self.chan = chan
        self.chan_out = chan_out
        self.spatial_shape = spatial_shape(grid)
        self.weights = nn.Parameter(torch.ones(chan_out, chan) * 0.001)

    def weight_tensor(self) -> torch.Tensor:
        """The read-out's matrix, ``(C_out, C_in)``."""
        return self.weights.detach()

    def forward(self, stack_in):
        """``(B, C_in, *spatial)`` -> ``(B, C_out, *spatial)``."""
        w = self.weights
        if w.dtype != stack_in.dtype:
            w = w.to(stack_in.dtype)
        # out-first matrix contracts the channel axis: W @ x over the stack
        return torch.einsum("ok,bk...->bo...", w, stack_in)

    def channel_report(self, *args, **kwargs):
        # report the channels (in-axis) term-first: (C_in, C_out)
        w = self.weights.detach().t().contiguous()
        ids, ww, mask = select_channels(w, None)
        return MuxReport(ids=ids, weights=ww, hard_weights=ww, mask=mask, label=__class__.__name__)


class SpatialReadoutMux(ReadoutMux):
    """A read-out whose matrix varies over space: ``(C_out, C_in, *spatial)``."""

    SPATIAL = True

    def __init__(self, chan, grid, chan_out=1):
        super().__init__(chan, grid, chan_out=chan_out)
        self.weights = nn.Parameter(
            torch.randn(self.chan_out, chan, *self.spatial_shape) * 0.001
        )

        # self.weights.scaling_factor = math.prod(self.spatial_shape)

    def forward(self, stack_in):
        w = self.weights
        if w.dtype != stack_in.dtype:
            w = w.to(stack_in.dtype)
        return torch.einsum("ok...,bk...->bo...", w, stack_in)

class TinySIREN(nn.Module):
    """Compact sinusoidal coordinate network mapping (*spatial, D) -> (C_out, C_in)."""

    def __init__(self, coords: torch.Tensor, c_in: int, c_out: int, hidden: int = 32, w0: float = 30.0):
        super().__init__()
        self.register_buffer("coords", coords)
        self.w0 = w0
        in_dim = coords.shape[-1]
        out_dim = c_out * c_in
        self.c_in = c_in
        self.c_out = c_out
        self.spatial_shape = coords.shape[:-1]

        self.in_proj = nn.Linear(in_dim, hidden)
        self.mid_proj = nn.Linear(hidden, hidden)
        self.out_proj = nn.Linear(hidden, out_dim)

        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            in_dim = self.in_proj.in_features
            self.in_proj.weight.uniform_(-1.0 / in_dim, 1.0 / in_dim)
            self.in_proj.bias.uniform_(-math.pi, math.pi)

            bound = math.sqrt(6.0 / self.mid_proj.in_features) / self.w0
            self.mid_proj.weight.uniform_(-bound, bound)
            self.mid_proj.bias.zero_()

            self.out_proj.weight.zero_()
            self.out_proj.bias.zero_()

    def forward(self) -> torch.Tensor:
        h1 = torch.sin(self.w0 * self.in_proj(self.coords))
        h2 = torch.sin(self.w0 * self.mid_proj(h1))
        out = self.out_proj(h2)  # (*spatial, C_out * C_in)
        n_spatial = len(self.spatial_shape)
        reshaped = out.reshape(*self.spatial_shape, self.c_out, self.c_in)
        perm = (n_spatial, n_spatial + 1, *range(n_spatial))
        wt = reshaped.permute(perm).contiguous()

        # wt = wt / torch.linalg.norm(wt)
        return wt

def _make_norm_coords(spatial_shape: tuple[int, ...], device, dtype) -> torch.Tensor:
    axes = [
        torch.linspace(-1.0, 1.0, size, device=device, dtype=dtype)
        for size in spatial_shape
    ]
    mesh = torch.meshgrid(*axes, indexing="ij")
    return torch.stack(mesh, dim=-1)

class SIRENReadoutMux(ReadoutMux):
    """A read-out whose matrix varies over space: ``(C_out, C_in, *spatial)``."""

    SPATIAL = True

    def __init__(self, chan, grid, chan_out=1, hidden: int = 64, w0: float = 30.0):
        super().__init__(chan, grid, chan_out=chan_out)
        self.shape = (self.chan_out, chan, *self.spatial_shape)

        coords = _make_norm_coords(self.spatial_shape, device=None, dtype=torch.float32)
        self.siren = TinySIREN(coords, c_in=chan, c_out=self.chan_out, hidden=hidden, w0=w0)
        # self.weights.scaling_factor = math.prod(self.spatial_shape)

    @property
    def weights(self):
        return self.siren()

    def forward(self, stack_in):
        w = self.siren()
        if w.device != stack_in.device or w.dtype != stack_in.dtype:
            w = w.to(device=stack_in.device, dtype=stack_in.dtype)
        return torch.einsum("ok...,bk...->bo...", w, stack_in)



class AttentionReadoutMux(ReadoutMux):
    """Input-adaptive read-out using channel attention per spatial location.

    Treats each spatial point's ``C_in`` stack entries as tokens:
    queries come from learnable output-channel queries (plus optional input
    context), while keys and values come from projections of ``stack_in``.
    Caches the adaptive weight tensor ``(B, C_out, C_in, *spatial)`` for
    :meth:`weight_tensor`.
    """

    SPATIAL = True

    def __init__(
        self,
        chan,
        grid,
        chan_out=1,
        d_model: int | None = None,
        num_heads: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__(chan, grid, chan_out=chan_out)
        # Drop static `nn.Parameter` weights since weights are dynamically generated
        del self.weights

        embed_dim = d_model if d_model is not None else max(chan, chan_out)
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        # Project input stack channels into keys and values: (B, C_in, *spatial)
        self.k_proj = nn.Conv1d(chan, embed_dim, kernel_size=1) if False else None
        self.to_k = nn.Linear(chan, embed_dim)
        self.to_v = nn.Linear(chan, embed_dim)

        # Learnable queries per output channel + context adaptation from pooled/local features
        self.out_queries = nn.Parameter(torch.randn(chan_out, embed_dim) * 0.02)
        self.ctx_to_q = nn.Linear(chan, embed_dim)
        self.out_proj = nn.Linear(embed_dim, 1)

        self._cached_weights: torch.Tensor | None = None

    def _compute_adaptive_weights(self, stack_in: torch.Tensor) -> torch.Tensor:
        """Return adaptive weights of shape ``(B, C_out, C_in, *spatial)``."""
        bsz, c_in = stack_in.shape[:2]
        spatial = stack_in.shape[2:]
        n_pos = math.prod(spatial) if spatial else 1

        # Flatten spatial axes -> (B, C_in, N) then permute to (B, N, C_in)
        x_flat = stack_in.reshape(bsz, c_in, n_pos).transpose(1, 2)

        # Keys & Values over the C_in channel tokens at each spatial position: (B, N, C_in, D)
        k = self.to_k(x_flat)
        v = self.to_v(x_flat)

        # Queries modulated by per-position mean channel state: (B, N, C_out, D)
        # Global channel context per batch: (B, 1, C_in) -> (B, 1, 1, D)
        ctx = self.ctx_to_q(x_flat.mean(dim=1, keepdim=True)).unsqueeze(2)  # (B, 1, 1, D)
        q = (self.out_queries.unsqueeze(0).unsqueeze(0) + ctx).expand(
            bsz, n_pos, self.chan_out, self.embed_dim
        )  # (B, N, C_out, D)

        # Reshape for multi-head attention across the C_in tokens:
        # (B * N * H, C_out, d_head) and (B * N * H, C_in, d_head)
        bnh = bsz * n_pos * self.num_heads
        q_mh = (
            q.reshape(bsz, n_pos, self.chan_out, self.num_heads, self.head_dim)
            .permute(0, 1, 3, 2, 4)
            .reshape(bnh, self.chan_out, self.head_dim)
        )
        k_mh = (
            k.reshape(bsz, n_pos, c_in, self.num_heads, self.head_dim)
            .permute(0, 1, 3, 2, 4)
            .reshape(bnh, c_in, self.head_dim)
        )
        v_mh = (
            v.reshape(bsz, n_pos, c_in, self.num_heads, self.head_dim)
            .permute(0, 1, 3, 2, 4)
            .reshape(bnh, c_in, self.head_dim)
        )

        # Attention weights over input channels: (B * N * H, C_out, C_in)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_scores = torch.bmm(q_mh, k_mh.transpose(1, 2)) * scale
        attn_probs = F.softmax(attn_scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            attn_probs = F.dropout(attn_probs, p=self.dropout)

        # Attended features per query & channel: (B * N * H, C_out, C_in, d_head)
        attended = attn_probs.unsqueeze(-1) * v_mh.unsqueeze(1)

        # Combine heads and project to scalar weight per (C_out, C_in): (B, N, C_out, C_in)
        attended = (
            attended.reshape(bsz, n_pos, self.num_heads, self.chan_out, c_in, self.head_dim)
            .permute(0, 1, 3, 4, 2, 5)
            .reshape(bsz, n_pos, self.chan_out, c_in, self.embed_dim)
        )
        w_flat = self.out_proj(attended).squeeze(-1)  # (B, N, C_out, C_in)

        # Reshape back to (B, C_out, C_in, *spatial)
        weights = w_flat.permute(0, 2, 3, 1).reshape(bsz, self.chan_out, c_in, *spatial)
        return weights

    def weight_tensor(self) -> torch.Tensor:
        """Return the cached adaptive weight tensor ``(B, C_out, C_in, *spatial)``."""
        if self._cached_weights is None:
            device = self.out_queries.device
            dtype = self.out_queries.dtype
            return torch.zeros(
                1, self.chan_out, self.chan, *self.spatial_shape, device=device, dtype=dtype
            )
        return self._cached_weights.detach()

    def forward(self, stack_in: torch.Tensor) -> torch.Tensor:
        """``(B, C_in, *spatial)`` -> ``(B, C_out, *spatial)``."""
        w = self._compute_adaptive_weights(stack_in)
        self._cached_weights = w
        if w.dtype != stack_in.dtype:
            w = w.to(stack_in.dtype)
        return torch.einsum("boki...,bk...->bo...", w, stack_in)

    def channel_report(self, *args, **kwargs):
        w = self.weight_tensor()
        # Average over batch and spatial axes -> (C_out, C_in), then transpose to (C_in, C_out)
        reduce_dims = (0, *range(3, w.ndim))
        w_mean = w.mean(dim=reduce_dims).t().contiguous()
        ids, ww, mask = select_channels(w_mean, None)
        return MuxReport(ids=ids, weights=ww, hard_weights=ww, mask=mask, label=__class__.__name__)

# the read-out mux, by name: the config picks the type, so the read-out can
# become a spatial (feature-learning) mux later without touching the code
_READOUTS = {
    "ternary": ReadoutMux,
    "spatial": SpatialReadoutMux,
    "siren": SIRENReadoutMux,
    "att": AttentionReadoutMux,
}

def _readout_mux(kind):
    """The read-out mux class for a config name.

    ``ternary`` is the plain signed-weight read-out; ``spatial`` is the
    variant whose matrix varies over space.  The name is what the config
    carries, so a different kind can be swapped in without changing the
    call site.
    """
    return _READOUTS.get(str(kind).lower(), ReadoutMux)