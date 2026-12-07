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
        self.scale = 0.001

    def term_entropy(self, p):
        flat = p.reshape(p.shape[0], -1)
        return -(flat * torch.log(flat + eps)).sum() / (math.log(p.shape[0] + eps) * flat.shape[1])

    def p(self, working_set, temp=1.0):
        # liveness of each term: (n,) for a plain mux, (n, *spatial) for a spatial one
        field = mag_field(working_set) if self.SPATIAL else None
        m = field if field is not None else mag(working_set)
        self._cached_alive = (m > 1e-10).detach()
        q = self.weights * self.scale
        return q, q, 0.0

    def _report_weights(self):
        # (C_out, C_in, n, *spatial) -> (n, C_out, C_in, *spatial)
        return self.weights.detach().movedim(2, 0) * self.scale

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

def _project_w_grad_orth(
    grad_w: torch.Tensor,
    grad_stack: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Projects grad_w (C_out, C_in, *spatial) orthogonal to mean grad_stack (C_in, *spatial)
    under the standard Euclidean inner product over (C_in, *spatial).
    """
    g_s = grad_stack.mean(dim=0)  # (C_in, *spatial)
    reduce_dims = tuple(range(1, grad_w.ndim))  # (C_in, *spatial)

    num = (grad_w * g_s.unsqueeze(0)).sum(dim=reduce_dims)  # (C_out,)
    den = (g_s * g_s).sum() + eps

    coeff = num / den  # (C_out,)
    view_shape = (-1,) + (1,) * (grad_w.ndim - 1)
    return grad_w - coeff.view(view_shape) * g_s.unsqueeze(0)


class _OrthogonalPairFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor, stack_in: torch.Tensor, eps: float = 1e-8):
        ctx.eps = eps
        return w, stack_in

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor | None, grad_stack: torch.Tensor | None):
        if grad_w is None or grad_stack is None:
            return grad_w, grad_stack, None
        return _project_w_grad_orth(grad_w, grad_stack, eps=ctx.eps), grad_stack, None

class SRMux(ReadoutMux):
    """A read-out whose matrix varies over space: ``(C_out, C_in, *spatial)``."""

    SPATIAL = True

    
    def forward(self, stack_in):
        """``(B, C_in, *spatial)`` -> ``(B, C_out, *spatial)``."""
        w = self.weights
        if w.device != stack_in.device or w.dtype != stack_in.dtype:
            w = w.to(device=stack_in.device, dtype=stack_in.dtype)
            
        # w, stack_in = _OrthogonalPairFn.apply(w, stack_in)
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

class SSRMux(SRMux):
    """A read-out whose matrix varies over space: ``(C_out, C_in, *spatial)``."""

    SPATIAL = True

    def __init__(self, chan, grid, chan_out=1):
        super().__init__(chan, grid, chan_out=chan_out)

        # self.ds_shape = [s // downscale for s in self.spatial_shape]
        self.un_weights = nn.Parameter(
            torch.randn(self.chan_out, chan, *self.spatial_shape) * 0.001 
        )

        self.pool = nn.Sequential(
            nn.CircularPad2d(3),
            nn.AvgPool2d(kernel_size=7, stride=1, padding=0),
        )

    def _svd_rotate(self, raw: torch.Tensor):
        c_out, c_in = raw.shape[0], raw.shape[1]
        spatial = raw.shape[2:]
        n_pos = math.prod(spatial) if spatial else 1
        c_tot = c_out * c_in

        # (C_out, C_in, *spatial) -> (C, N)
        mat = raw.reshape(c_tot, n_pos)
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)

        eig_fields = vh.reshape(c_out, c_in, *spatial)
        return eig_fields

    def _median(self, x_2d: torch.Tensor) -> torch.Tensor:
        """3x3 spatial median for (..., H, W) using replicate padding."""
        shape = x_2d.shape
        x_2d = x_2d.reshape(-1, 1, *shape[-2:])
        padded = F.pad(x_2d, (1, 1, 1, 1), mode="circular")  # (M, 1, H+2, W+2)
        patches = F.unfold(padded, kernel_size=3)  # (M, 9, H*W)
        med = patches.median(dim=1).values  # (M, H*W)
        return med.reshape(shape)

    @property
    def weights(self):

        
        w = self.un_weights
        # w = w / (w.abs().mean())


        lf = self.pool(w)
        hf = w - lf

        hf = hf + (F.softshrink(hf, 0.25 * (w.abs().mean().detach().item())) - hf).detach() #
        w = lf + hf
               
        # wt = self._svd_rotate(F.tanh(w))
        wt = w

        # flatten one channel
        wf = torch.empty_like(wt)
        wf[:,1:,...] = wt[:,1:,...] # demean
        wf[:,0,...] = 1.0 #wt[:,0,...].mean(dim=list(range(1,len(wt.shape)-1)), keepdim=True) # flat

        # wf = wf / wf.mean(dim=list(range(2,len(wt.shape))), keepdim=True) 

        return wf

class Sine(nn.Module):
    def forward(self, x):
        return torch.sin(x)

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

            # self.out_proj.weight.zero_()
            self.out_proj.weight.uniform_(-bound, bound)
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

    def __init__(self, chan, grid, chan_out=1, hidden: int = 128, w0: float = 30.0):
        super().__init__(chan, grid, chan_out=chan_out)
        self.shape = (self.chan_out, chan, *self.spatial_shape)

        coords = _make_norm_coords(self.spatial_shape, device=None, dtype=torch.float32)
        self.siren = TinySIREN(coords, c_in=chan, c_out=self.chan_out, hidden=hidden, w0=w0)
        # self.weights.scaling_factor = math.prod(self.spatial_shape)

        # self.mixer = nn.Parameter(
        #     torch.randn(self.chan_out, chan) * 0.1 
        # )

    @property
    def weights(self):
        return F.tanh(self.siren())

    # def forward(self, stack_in):
    #     """``(B, C_in, *spatial)`` -> ``(B, C_out, *spatial)``."""
    #     w = self.weights
    #     if w.device != stack_in.device or w.dtype != stack_in.dtype:
    #         w = w.to(device=stack_in.device, dtype=stack_in.dtype)
            
    #     # w, stack_in = _OrthogonalPairFn.apply(w, stack_in)
    #     # out-first matrix contracts the channel axis: W @ x over the stack
    #     return torch.einsum("ok...,ka,ba...->bo...", w, self.mixer, stack_in)    

import torch
import torch.nn as nn
import torch.nn.functional as F


class NNReadoutMux(SRMux):
    """A read-out whose matrix varies over space: ``(C_out, C_in, *spatial)``."""

    SPATIAL = True

    def __init__(self, chan, grid, chan_out=1, hidden: int = 128):
        super().__init__(chan, grid, chan_out=chan_out)

        self.c = self.chan_out * chan
        self.shape = (self.chan_out, chan, *self.spatial_shape)

        coords = _make_norm_coords(self.spatial_shape, device=None, dtype=torch.float32)
        # (H, W, 2) -> (1, 2, H, W)
        self.register_buffer("pos", coords.permute(2, 0, 1).unsqueeze(0))

        self.net = nn.Sequential(
            nn.Conv2d(2, hidden, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.Conv2d(hidden, self.c, kernel_size=3, padding=1),
            Sine(),
        )

    @property
    def weights(self):
        smoothed = self.net(self.pos)
        return smoothed.view(self.shape)


# the read-out mux, by name: the config picks the type, so the read-out can
# become a spatial (feature-learning) mux later without touching the code
_READOUTS = {
    "ternary": ReadoutMux,
    "spatial": SpatialReadoutMux,
    "ssr": SSRMux,
    "siren": SIRENReadoutMux,
    "nn": NNReadoutMux,
}

def _readout_mux(kind):
    """The read-out mux class for a config name.

    ``ternary`` is the plain signed-weight read-out; ``spatial`` is the
    variant whose matrix varies over space.  The name is what the config
    carries, so a different kind can be swapped in without changing the
    call site.
    """
    return _READOUTS.get(str(kind).lower(), ReadoutMux)