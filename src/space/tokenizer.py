import math
import random
from enum import IntEnum, auto
from typing import Dict, List, Optional, Sequence, Tuple, Union, Callable, Any
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm

import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('matplotlib').setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# TODO extend to multidimensionality / matrix / vector / tensor equations
## needs to add physical dimension to token
## needs a PhysicalTensor class to extract tensor constants
## needs to handle tensor contractions and maybe Einstein summation notation...
## quite difficult for now as solver doesn't support either yet

from .util import *
from .token import *
from .operator import *
from .report import render_op, render_gate, plot_stack
from .plot import (
    collect_weights,
    plot_weight_matmul,
    plot_weight_flow,
    plot_weight_projection,
)
from .diagram import Diagram, render_diagram
from .param import (
    OpParamV3,
    OpParamV4,
)
from .param.mux import _READOUTS, _readout_mux

from .opt.GNA import GradNormAdam




# the op's parameter set, by name: the config picks the mux, so the weights
# can be spatial (2D weights over xy) without touching the code
_PARAMS = {
    "v3": OpParamV3,
    "v4": OpParamV4,
}


def operator_bases(kind="v3"):
    """The operator's bases for a config name.

    The second base is the op's parameter set -- it carries the mux, so
    it is what decides whether the weights are a plain matrix or a spatial
    one.  The name comes from the config, the same way the read-out's
    type does.
    """
    param = _PARAMS.get(str(kind).lower(), OpParamV3)
    return [OpRep, OpMux, param]


class Vocab:

    def __init__(
        self,
        tokens: List[Token],
        seq_len: int = 64,
        operator_bases = None,
        **kwargs,
    ):
        self.seq_len = seq_len
        # self.tokens = [UNK, *tokens]
        self.tokens = tokens
        self.arity = [t.arity for t in self.tokens]

        self.token_to_id = {
            token.token: i for i, token in enumerate(self.tokens)
        }
        self.id_to_token = {
            i: token.token for i, token in enumerate(self.tokens)
        }
        self.id_to_arity = {
            i: token.arity for i, token in enumerate(self.tokens)
        }

        print([token.token for token in self.tokens])
        # self.pad_token_id = self.token_to_id["<unk>"]
        # The operator's bases carry the mux: the second one is the op's
        # parameter set, and it is what makes the weights a matrix (and
        # what makes them spatial).  The default is the plain ternary mux.
        #
        # ``_Operator`` is the built operator class the caller hands in;
        # ``operator_bases`` is the same thing one level down, so either
        # can choose the mux.
        if operator_bases is None:
            built = kwargs.get("_Operator")
            if built is not None:
                self._Operator = built
            else:
                operator_bases = [OpRep, OpMux, OpParam]
        if operator_bases is not None:
            self._Operator = Operator(operator_bases)
        # The grid carries the hidden width in its channel slot, so every
        # app has the same layout: ``(B, chan, *spatial)``.  A grid that
        # has no channel slot gets one; a grid that has one takes the
        # config's ``chan``.
        grid = tuple(kwargs['grid'])  # B [CHW]
        chan = kwargs.get('chan', None)
        self.mux_type = kwargs.get('_mux_type', 'chan')
        if self.mux_type == 'act':
            assert chan is None or chan == len(self.tokens), f"{chan}, {len(self.tokens)}"
            chan = len(self.tokens)

        self.had_channels = len(grid) >= 3
        if not self.had_channels:
            # no channel slot: insert one (a 1D grid is ``(B, W)``)
            grid = (grid[0], 1 if chan is None else chan, *grid[1:])
        else:
            grid = (grid[0], grid[1] if chan is None else chan, *grid[2:])
        self.shape = grid # B [CHW]

    def __len__(self):
        return len(self.tokens)

    def rep_from_str(self, token_str: str) -> int:
        _id = self.token_to_id.get(token_str.strip().lower(), -1)
        return _id 

    def tokenize_str(self, _str: str):
        ops = []
        toks = _str.split(" ")

        passthrough = 1.0
        # passthrough = 0.5
        
        init_kwargs = {
            "tokens": self.tokens,
            "arity": self.arity,
            "token_id": -1,
            "token_init": None,
            "gate_init": passthrough,
            "shape": self.shape,
            "max_seq_len": self.seq_len,
            "_seq_id": 0,
            "_mux_type": self.mux_type,

        }

        for i, s in enumerate(toks):
            _id = self.rep_from_str(s)
            if _id == -1:
                t = None
                passthrough = passthrough  #torch.rand((1,)).item()
            else:
                passthrough = passthrough 
                # passthrough = 0.1 # regardless we use passthrough to start from nothing
                t = self.tokens[_id]()
            ops.append(self._Operator(
                init = {
                    **init_kwargs,
                    "token_id": _id,
                    "token_init": t,
                    "gate_init": passthrough,
                    "_seq_id": i,
                },
            ))

        if len(toks) < self.seq_len:
            ops.extend([self._Operator(init={
                **init_kwargs, 
                "_seq_id": i, 
            }) for i in range(len(toks), self.seq_len)])

        # print(ops[0].__dict__)
        return ops

class Stack(nn.Module):
    def __init__(self, init_str: str, vocab: Vocab, T0=20, **kwargs):
        super().__init__()
        self.vocab = vocab

        self.ops = nn.ModuleList(
            self.vocab.tokenize_str(init_str)
        )

        self.capacity = kwargs.get("capacity", 4)
        # `chan` is the hidden width: the stack carries that many channels and
        # the ops mix their terms through a matrix instead of a linear
        # combination. 
        self.chan = tuple(self.vocab.shape)[1]
        self.chan_out = kwargs.get('chan_out', 1)
        self.grid = tuple(self.vocab.shape)

        # self.stack = self.init_stack
        self.register_buffer('stack', torch.ones((self.capacity, *self.grid)))

        # the read-out: a mux that mixes the stack's channels into the single
        # output channel.  Its type is chosen from config, like the ops'.
        self.readout = _readout_mux(kwargs.get("readout", "ternary"))(
            chan=self.chan, chan_out=self.chan_out, grid=self.grid
        )

        self.pool = nn.Sequential(
            nn.CircularPad2d(1),
            nn.AvgPool2d(kernel_size=3, stride=1, padding=0),
        )

        self.T0 = T0
        self.temp = nn.Parameter(torch.ones(self.vocab.seq_len))
        self.gate_temp = nn.Parameter(torch.tensor(1.0))

        # self.output_logits = nn.Parameter(torch.zeros(min(self.vocab.seq_len, self.capacity)))
        # self.output_logits.data[-1] = 1.0
        # self.output_temp = 1.0

        self._iter = kwargs.get('_iter', 2000)
        self.output_scale = kwargs.get('_out_scale', 1.0)

    def T(self, temp, scale=1.0):
        return scale * F.sigmoid(temp) + eps # 0.01

    # def init_stack(self, device=None, dtype=torch.float32):
    #     return torch.ones((self.capacity, *self.vocab.shape), dtype=dtype, device=device)
    #     # return torch.stack([torch.tensor(self.vocab.tokens[0]()(None),device=device) for i in range(self.capacity)], dim=0)

    def reset_accum(self):
        self._term_entropy = torch.tensor(0.0)

    def _lift_channels(self, stack):
        """Bring a stack to the hidden width.

        The stack carries ``chan`` channels, but an incoming value -- the
        evaluator's field, say -- can have just one.  The channel axis is
        lifted by repeating the value, the same way a term with a single
        channel is lifted to the hidden width before the mux contracts it.
        """
        # the stack is the grid with a capacity axis in front, so the
        # channel axis is the grid's channel axis, one further along
        nsp = len(self.grid) - 2          # the spatial axes of the grid
        axis = stack.dim() - nsp - 1      # the channel axis
        if stack.shape[axis] == self.chan:
            return stack
        reps = [1] * stack.dim()
        reps[axis] = self.chan
        return stack.repeat(*reps)

    def forward(self, stack_in=None, _eval=False, **kwargs):
        stack = stack_in if stack_in is not None else self.stack
        stack = self._lift_channels(stack)
        # print(stack.shape)
        temp = self.T(self.temp, self.T0)
        gate_temp = self.T(self.gate_temp)
        mux_val = []

        if _eval:
            gate_temp = self.T(self.gate_temp, 0.0)
            kwargs['hardness'] = 1.0

        # print('FWD', stack.shape)

        _entropy = 0.0
        for i, op in enumerate(self.ops):
            stack, _term_entropy, _gate_entropy, p = op(stack, temp = temp[i], gate_temp = gate_temp, **kwargs)
            # stack_in = stack_in[-self.max_depth:]
            _entropy = _entropy + _term_entropy + _gate_entropy / len(self.vocab.tokens)
            mux_val.append(p)


        # mux_val = torch.stack(mux_val, dim=0) # stack n [yx]

        # # should not be deficient rank
        # loss = logdet_si_loss(mux_val) * 15
        # loss.backward(retain_graph=True)

        # elems = stack[-self.vocab.seq_len:].to(torch.float32)
        # attn_weights = F.softmax(self.output_logits / self.output_temp, dim=0).to(torch.float32)
        # out = torch.einsum("s..., s -> ...", elems, attn_weights) # provides gradient, bypass constants that gradient block
        # return out
        
        # assign cached vars
        self._term_entropy = self._term_entropy + _entropy

        out = self.readout(stack[-1]) # assumed linear
        # last element, read out to one channel
        # a 1D app has no channel slot of its own, so the read-out's single
        # channel is squeezed away -- the output keeps the app's own shape
        if not self.vocab.had_channels:
            out = out.squeeze(1)
        return out * self.output_scale

    @torch.no_grad()
    def report(self, threshold = 0.05):
        """Structured report of the stack: mux weights/probabilities, gates.

        The list is parallel to ``self.ops``; each entry carries the mux of
        that op (which channels are on, with what weight, with what
        probability) and its gate.  A spatial mux plugs into this without any
        change here -- see ``space/report.py``.
        """
        temp = self.T(self.temp, self.T0)
        gate_temp = self.T(self.gate_temp)

        reports = []
        for i, op in enumerate(self.ops):
            r = op.report(temp=temp[i], gate_temp=gate_temp)
            r.index = i
            reports.append(r)
        return reports

    @torch.no_grad()
    def diagram(self, threshold = 0.05):
        """The stack, drawn as a terminal diagram.

        The horizontal axis is the operand stack (top of the stack on the
        left, as the machine reads it), the vertical axis is the ops in
        execution order.  See ``space/diagram.py``.
        """
        return Diagram.from_reports(
            self.report(threshold=threshold),
            self.vocab.arity,
            self.vocab.id_to_token.get,
            self.capacity,
        )



    @torch.no_grad()
    def detokenize(self, threshold=0.05, color=True) -> str:
        reports = self.report(threshold=threshold)
        name = self.vocab.id_to_token.get

        diag = Diagram.from_reports(reports, self.vocab.arity, name, self.capacity)
        picture = render_diagram(diag, threshold=threshold, color=color)

        return f"\n\n{picture}\n\n"

    @torch.no_grad()
    def plot_report(self, path = None, threshold = 0.05):
        """Plot the mux weights (and probabilities) of the whole stack."""
        return plot_stack(self.report(threshold=threshold), self.vocab.id_to_token.get, path=path)

    @torch.no_grad()
    def plot_weights(self, path = None, version = "matmul", equation_latex = None):
        """The whole stack's weights, drawn.

        ``equation_latex`` is the simplified stack equation in LaTeX; the
        projection plot renders it as the figure's title in mathtext, so the
        picture names the function the weights spell.  A plotter that does not
        use it simply ignores the keyword.

        Three versions, all reading the same collected data:

        ``"matmul"``  the stack runs right to left, each op drawn as one
            matrix multiplication -- the terms on the left, summed in the
            middle, the weights on the right.
        ``"flow"``  the stack runs left to right in execution order, each
            op drawn as a slab in depth.
        ``"projection"``  the whole stack as one table: the terms run
            down the page, the layers across it, and every cell is that
            pair's channel matrix drawn as a matrix.

        The counterpart of :meth:`plot_report`: that one draws a table of
        per-op heatmaps, this one draws the entire stack as one map.
        """
        plotter = {
            "matmul": plot_weight_matmul,
            "flow": plot_weight_flow,
            "projection": plot_weight_projection,
        }[version]
        return plotter(self.collected_weights(), path=path,
                       equation_latex=equation_latex)

    @torch.no_grad()
    def collected_weights(self):
        """The stack's weights, gathered for the weight plots.

        Everything the plots need in one object: the ops' matrices, the
        read-out's, and the constant ``1`` -- the affine's scale and
        shift, which is one more term of every op's sum.
        """
        ops = [op.weight_tensor().cpu() for op in self.ops]
        if self.vocab.mux_type == 'act':
            ops = [w.movedim(2, 1).reshape(self.chan, self.chan, self.chan, *w.shape[3:]).transpose(1, 2)
                   for w in ops]
        scales, offsets = [], []
        for op in self.ops:
            aff = getattr(op, "affine", None)
            if aff is None:
                scales.append(torch.ones(self.chan))
                offsets.append(torch.zeros(self.chan))
                continue
            # the affine is per channel: both its scale and its shift carry
            # one number per channel, and the shift is not collapsed to one
            # -- the constant term's value differs across the channels.
            scales.append(aff.affine_scale.detach().reshape(-1).cpu())
            offsets.append(aff.affine_shift.detach().reshape(-1).cpu())
        return collect_weights(
            ops=ops,
            scales=torch.stack(scales) if scales else torch.zeros(0),
            offsets=torch.stack(offsets) if offsets else torch.zeros(0),
            readout=self.readout.weight_tensor().cpu() * self.output_scale,
            names=[self.vocab.id_to_token.get(i, "t{}".format(i))
                   for i in range(len(self.vocab))],
            # each name's arity travels with it: an arity-0 name is a
            # dictionary input field, and ``space/sym`` reads that off the same
            # vocabulary the stack trained on rather than restating it
            arities=[self.vocab.id_to_arity.get(i, 1)
                     for i in range(len(self.vocab))],
        )

    @torch.no_grad()
    def weight_tensors(self) -> Dict[str, torch.Tensor]:
        """Per-op matrices ``(C_out, C_in, n_terms)`` (``+ *spatial``), plus
        ``"readout"`` ``(C_out, C_in)`` -- the read-out mixes channels, not terms."""
        out = {}
        for i, op in enumerate(self.ops):
            out[f"op{i}"] = op.weight_tensor().cpu()
        out["readout"] = self.readout.weight_tensor().cpu()
        return out

    @torch.no_grad()
    def weight_stack(self) -> Dict[str, torch.Tensor]:
        """The stack's weights as two tensors.

        ``ops``     ``(n_ops, C_out, C_in, n_terms)`` -- "L C_out C_in", terms
                     trailing (``+ *spatial`` for a spatial mux).
        ``readout`` ``(C_out, C_in)`` -- kept separate: it mixes the stack's
                     channels, not the vocabulary's terms.
        """
        ops = [op.weight_tensor().cpu() for op in self.ops]
        return {
            "ops": torch.stack(ops) if ops else torch.zeros(0),
            "readout": self.readout.weight_tensor().cpu(),
        }

    def sym(self, **options):
        """The stack's simplifier, with the weights already collected.

        The variant and its options come from the app's config, the way the
        action's do -- see :func:`space.sym.make_sym`.  Without an app
        supplying its own symbols and rules, the defaults are used.
        """
        from space.sym import make_sym

        app = self.vocab_sym() if hasattr(self.vocab, "sym") else None
        return make_sym(**{**(app or {}), "weights": self.collected_weights(), **options})

    def pretrain(self, **options):
        """What the variant needs before search -- a dummy for two of them.

        Called by default before the search loop, the way the user asked: the
        search entry point needs no knowledge of which variant is active,
        because the simplifier itself decides whether there is anything to
        learn.  Returns the learned model, or ``None``.
        """
        return self.sym(**options).pretrain(self, **options)

    @torch.no_grad()
    def simplify(self, **options):
        """The stack's equation, and the equation simplified.

        Companion of :meth:`plot_weights`: that one draws the weights, this one
        says what they mean.  ``pretrain`` runs first when the variant needs
        it, so a caller can call either method on its own.
        """
        sym = self.sym(**options)
        sym.pretrain(self, **options)
        return sym.simplify()

    def vocab_sym(self):
        """No app rules by default; an app may override this."""
        return {}

    def _train(self, _eval, lr=1e-2, **kwargs):
        """Train the stack.

        Device/precision handling, metric logging, and artifact capture are
        all provided by the ambient environment (e.g. a
        ``with run_manager:`` block) — this method has no knowledge of them.
        """
        opt = create_optimizer(self, torch.optim.Adam, lr)

        for i in tqdm(range(self._iter)):
            opt.zero_grad()

            self.reset_accum()

            loss_target = _eval.loss(self.forward)

            loss_entropy = self._term_entropy
            loss_temp = self.T(self.temp).pow(2.0).mean()
            loss_gate = self.T(self.gate_temp).pow(2.0).mean()

            # x = self.readout.weights
            # w = x.abs().mean()
            # y = x / w
            # y = torch.round(y) * w # quantized
            # loss_quant = (x - self.pool(x)).pow(2).mean()

            # logger.debug(f"Loss target: {loss_target.item():.2e}, loss_entropy: {loss_entropy.item():.2e}, temp: {F.sigmoid(self.temp).mean().item():.2e}, loss gate: {loss_gate.item():.2e}")
            # NEW loss formulation

            # converged = i > (self._iter//2)
            # b = 1.0 if converged else 0
            loss = loss_target #+ b * loss_quant

            # converged = (loss_target < 1e-6)
            # b = 0 # 1 if converged else 0
            # c = 0 #1e-4 if converged else 0
            # loss = loss_target + b * loss_entropy + c * loss_temp + 1e-4 * loss_gate

            loss.backward()
            opt.step()

            # Log metrics via RunManager
            last = (i == self._iter - 1)
            if (i % 100 == 0 or last):
                z_hat = _eval(self.forward, limit = not last)
                z_hat_hard = _eval(self.forward, _eval=True, limit = not last)
                loss_soft = _eval.metric(z_hat, _eval.target)
                loss_hard = _eval.metric(z_hat_hard, _eval.target)

                metrics = {
                        "loss_hard": loss_hard.item(),
                        "loss_hard_relmse": (loss_hard / (torch.var(_eval.target) + 1e-14)).item(),
                        "loss_soft": loss_soft.item(),
                        "loss_soft_relmse": (loss_soft / (torch.var(_eval.target) + 1e-14)).item(),
                        "loss_train": loss_target.item(),
                        "loss_entropy": loss_entropy.item(),
                        "loss_gate": loss_gate.item(),
                        "temp_mean": F.sigmoid(self.temp).mean().item(),
                    }

                logger.info("", extra={
                    "metrics": metrics,
                    "step": i,
                })
                logger.info(f"\nIteration {i}: {self.detokenize()} {metrics}")
                _eval.plot(z_hat_hard.detach(), z_hat.detach(), _eval.target, i, limit = not last)