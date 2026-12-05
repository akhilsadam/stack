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
        if w.device != stack_in.device or w.dtype != stack_in.dtype:
            w = w.to(device=stack_in.device, dtype=stack_in.dtype)
        # out-first matrix contracts the channel axis: W @ x over the stack
        return torch.einsum("ok,bk...->bo...", w, stack_in)


    def channel_report(self, *args, **kwargs):
        # report the channels (in-axis) term-first: (C_in, C_out)
        w = self.weights.detach().t().contiguous()
        ids, ww, mask = select_channels(w, None)
        return MuxReport(ids=ids, weights=ww, hard_weights=ww, mask=mask, label=__class__.__name__)

        
def _project_spatial_grad(grad_w: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Removes spatial-gradient alignment with w across trailing spatial axes."""
    spatial_dims = tuple(range(2, w.ndim))
    dw = torch.stack([torch.diff(w, dim=d, prepend=w.narrow(d, 0, 1)) for d in spatial_dims], dim=-1)
    dg = torch.stack([torch.diff(grad_w, dim=d, prepend=grad_w.narrow(d, 0, 1)) for d in spatial_dims], dim=-1)

    # Project out component of dg along dw per (C_out, C_in, *spatial)
    dot = (dg * dw).sum(dim=-1)
    denom = (dw * dw).sum(dim=-1) + eps
    alpha = (dot / denom).unsqueeze(-1)
    dg_orth = dg - alpha * dw

    # Fold orthogonalized finite differences back into grad_w
    adj = torch.zeros_like(grad_w)
    for idx, d in enumerate(spatial_dims):
        adj = adj + dg_orth.select(dim=-1, index=idx)
    return grad_w + 0.1 * (adj - grad_w)
    
class SRMux(ReadoutMux):
    """A read-out whose matrix varies over space: ``(C_out, C_in, *spatial)``."""

    SPATIAL = True

    
    def forward(self, stack_in):
        """``(B, C_in, *spatial)`` -> ``(B, C_out, *spatial)``."""
        w = self.weights
        if w.device != stack_in.device or w.dtype != stack_in.dtype:
            w = w.to(device=stack_in.device, dtype=stack_in.dtype)


        if w.requires_grad and torch.is_grad_enabled():
            x_energy = (stack_in.detach() * stack_in.detach()).mean(dim=0).sum(dim=tuple(range(1, w.ndim)))
            w_ref = w.detach()

            def _hook(grad_w: torch.Tensor) -> torch.Tensor:
                reduce_dims = tuple(range(1, w_ref.ndim))
                w_sq = (w_ref * w_ref).sum(dim=reduce_dims)
                scale = 1.0 / (w_sq + x_energy + 1e-6)
                grad_w_proj = grad_w * scale.view((-1,) + (1,) * (w_ref.ndim - 1))
                return _project_spatial_grad(grad_w_proj, w_ref) if w_ref.ndim > 2 else grad_w_proj

            w.register_hook(_hook)

        # out-first matrix contracts the channel axis: W @ x over the stack
        return torch.einsum("ok...,bk...->bo...", w, stack_in)


class SpatialReadoutMux(SRMux):
    """A read-out whose matrix varies over space: ``(C_out, C_in, *spatial)``."""

    SPATIAL = True

    def __init__(self, chan, grid, chan_out=1):
        super().__init__(chan, grid, chan_out=chan_out)
        self.un_weights = nn.Parameter(
            torch.randn(self.chan_out, chan, *self.spatial_shape) * 0.001
        )

        # self.weights.scaling_factor = math.prod(self.spatial_shape)

    @property
    def weights(self):
        return F.tanh(self.un_weights)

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

class SIRENReadoutMux(SRMux):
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
        return F.tanh(self.siren())


class AttentionReadoutMux(ReadoutMux):
    """Input-adaptive read-out using scaled dot-product attention over stack channels."""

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
        del self.weights

        embed_dim = d_model if d_model is not None else max(chan, chan_out)
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        # Per-channel token projections across the C_in channels
        self.in_proj = nn.Linear(1, embed_dim)
        self.to_k = nn.Linear(embed_dim, embed_dim)
        self.to_v = nn.Linear(embed_dim, embed_dim)

        # Learnable queries per output channel + pooled spatial context
        self.out_queries = nn.Parameter(torch.randn(chan_out, embed_dim) * 0.02)
        self.ctx_to_q = nn.Linear(chan, embed_dim)
        self.weight_head = nn.Linear(embed_dim, 1)

        self._cached_weights: torch.Tensor | None = None

    def _compute_adaptive_weights(self, stack_in: torch.Tensor) -> torch.Tensor:
        """Compute adaptive weights of shape ``(B, C_out, C_in, *spatial)``."""
        bsz, c_in = stack_in.shape[:2]
        spatial = stack_in.shape[2:]
        n_pos = math.prod(spatial) if spatial else 1
        h = self.num_heads
        d = self.head_dim
        c_out = self.chan_out

        # (B, C_in, N) -> (B, N, C_in)
        x_bnk = stack_in.reshape(bsz, c_in, n_pos).transpose(1, 2)

        # Embed each scalar channel value as a token: (B, N, C_in, E)
        tok = self.in_proj(x_bnk.unsqueeze(-1))

        # Keys & values: (B, N, H, C_in, D)
        k = self.to_k(tok).view(bsz, n_pos, c_in, h, d).permute(0, 1, 3, 2, 4)
        v = self.to_v(tok).view(bsz, n_pos, c_in, h, d).permute(0, 1, 3, 2, 4)

        # Global channel summary per batch: (B, C_in) -> (B, E)
        global_ctx = self.ctx_to_q(x_bnk.mean(dim=1))

        # Queries per batch, spatial location, head, and output channel: (B, N, H, C_out, D)
        q_base = self.out_queries.view(1, 1, c_out, h, d) + global_ctx.view(bsz, 1, 1, h, d)
        q = q_base.expand(bsz, n_pos, c_out, h, d).permute(0, 1, 3, 2, 4)

        # Attention scores over C_in tokens: (B, N, H, C_out, C_in)
        scores = torch.einsum("bnhod,bnhkd->bnhok", q, k) / math.sqrt(d)
        attn = F.softmax(scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            attn = F.dropout(attn, p=self.dropout)

        # Attended values per (B, N, C_out, C_in, H, D)
        attended = torch.einsum("bnhok,bnhkd->bnokhd", attn, v)
        attended_flat = attended.reshape(bsz, n_pos, c_out, c_in, self.embed_dim)

        # Project to scalar weight per (B, N, C_out, C_in) -> (B, C_out, C_in, *spatial)
        w_bnok = self.weight_head(attended_flat).squeeze(-1)
        return w_bnok.permute(0, 2, 3, 1).reshape(bsz, c_out, c_in, *spatial)

    def weight_tensor(self) -> torch.Tensor:
        """Return cached adaptive weight tensor ``(B, C_out, C_in, *spatial)`` or zeros."""
        if self._cached_weights is None:
            return torch.zeros(
                1,
                self.chan_out,
                self.chan,
                *self.spatial_shape,
                device=self.out_queries.device,
                dtype=self.out_queries.dtype,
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
    # "att": AttentionReadoutMux,
}

def _readout_mux(kind):
    """The read-out mux class for a config name.

    ``ternary`` is the plain signed-weight read-out; ``spatial`` is the
    variant whose matrix varies over space.  The name is what the config
    carries, so a different kind can be swapped in without changing the
    call site.
    """
    return _READOUTS.get(str(kind).lower(), ReadoutMux)