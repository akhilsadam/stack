import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Union, Sequence
from dataclasses import dataclass
import traceback
import logging

from jpcm import draw
from matplotlib import pyplot as plt

from qg.solver.opt.basis import to_physical, to_spectral
from qg.solver.qg import QG
from qg.solver.integrator import Integrator
from omegaconf import OmegaConf

from apps.qg.action import QGAction
from search.action import make_action
from space.util import eps
from space.token import make_static_token
from space.tokenizer import Vocab


# --- monkey patch torch.nan_to_num to support complex autograd tensors ---
_orig_nan_to_num = torch.nan_to_num
def _safe_nan_to_num(input, *args, **kwargs):
    if input.is_complex() and input.requires_grad:
        return torch.complex(
            _orig_nan_to_num(input.real, *args, **kwargs),
            _orig_nan_to_num(input.imag, *args, **kwargs)
        )
    return _orig_nan_to_num(input, *args, **kwargs)
torch.nan_to_num = _safe_nan_to_num
# ------------------------------------------------------------------------

def norm(x, f, rel_eps=1e-2, max_scale=10.0):
    return f(x)

@dataclass
class _LaTeXNode:
    text: str
    prec: int
    is_leaf: bool = False

def rpn_to_latex(rpn: Union[str, Sequence[str]]) -> str:
    """Converts an RPN token string or sequence into a formatted LaTeX string."""
    if isinstance(rpn, str):
        tokens = [t for t in rpn.strip().split() if t]
    else:
        tokens = list(rpn)

    if not tokens:
        return ""

    greek_vars = {
        "q": r"q", "psi": r"\psi", "ph": r"\hat{\psi}", "omega": r"\omega", "alpha": r"\alpha", 
        "beta": r"\beta", "gamma": r"\gamma", "delta": r"\delta", "theta": r"\theta", 
        "phi": r"\phi", "pi": r"\pi", "sigma": r"\sigma", "lambda": r"\lambda", 
        "mu": r"\mu", "nu": r"\nu", "rho": r"\rho", "tau": r"\tau", "chi": r"\chi", 
        "eta": r"\eta", "zeta": r"\zeta", "epsilon": r"\epsilon",
    }

    def _paren(node: _LaTeXNode, min_prec: int) -> str:
        if node.prec < min_prec:
            return rf"\left({node.text}\right)"
        return node.text

    stack: List[_LaTeXNode] = []

    for token in tokens:
        t_low = token.lower()

        # Binary operators
        if t_low in ("+", "-", "*", "mul", "/", "div", "^", "pow", "jacobian"):
            if len(stack) < 2:
                raise ValueError(f"Invalid RPN expression: insufficient operands for binary operator '{token}'")
            b = stack.pop()
            a = stack.pop()

            if t_low == "+":
                text = f"{_paren(a, 1)} + {_paren(b, 1)}"
                prec = 1
            elif t_low == "-":
                text = f"{_paren(a, 1)} - {_paren(b, 2)}"
                prec = 1
            elif t_low in ("*", "mul"):
                text = rf"{_paren(a, 2)} \cdot {_paren(b, 2)}"
                prec = 2
            elif t_low in ("/", "div"):
                text = rf"\frac{{{a.text}}}{{{b.text}}}"
                prec = 4
            elif t_low in ("^", "pow"):
                text = f"{{{_paren(a, 4)}}}^{{{b.text}}}"
                prec = 3
            elif t_low == "jacobian":
                text = rf"J\left({a.text}, {b.text}\right)"
                prec = 4
            stack.append(_LaTeXNode(text, prec))

        # Unary operators
        elif t_low in (
            "neg", "dx", "dy", "lap", "invlap", "nabla", "del", "laplacian",
            "delta", "del2", "invlaplacian", "lapinv", "sqrt", "cos", "sin",
            "cosh", "sinh", "tanh", "exp", "square", "cube", "abs"
        ):
            if len(stack) < 1:
                raise ValueError(f"Invalid RPN expression: insufficient operands for unary operator '{token}'")
            a = stack.pop()

            if t_low == "neg":
                text = f"-{_paren(a, 2)}"
                prec = 1
            elif t_low in ("dx",):
                text = rf"\partial_x {_paren(a, 4)}"
                prec = 4
            elif t_low in ("dy",):
                text = rf"\partial_y {_paren(a, 4)}"
                prec = 4
            elif t_low in ("lap", "laplacian", "delta", "del2"):
                text = rf"\nabla^2 {_paren(a, 4)}"
                prec = 4
            elif t_low in ("invlap", "invlaplacian", "lapinv"):
                text = rf"\nabla^{{-2}} {_paren(a, 4)}"
                prec = 4
            elif t_low in ("nabla", "del"):
                text = rf"\nabla {_paren(a, 4)}"
                prec = 4
            elif t_low == "sqrt":
                text = rf"\sqrt{{{a.text}}}"
                prec = 4
            elif t_low in ("cos", "sin", "cosh", "sinh", "tanh", "exp"):
                text = rf"\{t_low}\left({a.text}\right)"
                prec = 4
            elif t_low == "square":
                text = f"{{{_paren(a, 4)}}}^2"
                prec = 4
            elif t_low == "cube":
                text = f"{{{_paren(a, 4)}}}^3"
                prec = 4
            elif t_low == "abs":
                text = rf"\left|{a.text}\right|"
                prec = 4
            stack.append(_LaTeXNode(text, prec))

        # Operands
        else:
            text = greek_vars.get(t_low, token)
            stack.append(_LaTeXNode(text, 4, is_leaf=True))

    if len(stack) != 1:
        raise ValueError(f"Invalid RPN expression: ended with {len(stack)} items on stack for input '{rpn}'")

    return str(stack[0].text)


import torch.fft as fft

def down_spectral(q: torch.Tensor, ny_c: int, nx_c: int, dealias_fn=None) -> torch.Tensor:
    """Truncate 2D field q (..., Ny_f, Nx_f) in Fourier space to (ny_c, nx_c)."""
    ny_f, nx_f = q.shape[-2], q.shape[-1]
    assert ny_c <= ny_f and nx_c <= nx_f, "Coarse grid must not exceed fine grid"
    assert ny_c % 2 == 0, "Expected even ny_c for symmetric k_y truncation"

    qh = fft.rfft2(q, norm="ortho") 
    kx_end = nx_c // 2 + 1
    ky_pos = ny_c // 2
    ky_neg_start = ny_f - (ny_c // 2)

    qh_pos = qh[..., :ky_pos, :kx_end]
    qh_neg = qh[..., ky_neg_start:, :kx_end]
    qh_c = torch.cat([qh_pos, qh_neg], dim=-2)

    if dealias_fn is not None:
        qh_c = dealias_fn(qh_c)

    return fft.irfft2(qh_c, s=(ny_c, nx_c), norm="ortho") 

def build_vocab(**_kwargs) -> Vocab:
    """Vocabulary of QG tokens understood by both the embedder and ``qg``."""
    token_specs = [

        
        # ("lω", 0, lambda stack, **kwargs: kwargs.get("lap_func", lambda z: z)(kwargs.get("q", 0.0))),
        # (r"\omega", 0, lambda stack, **kwargs: kwargs.get("q", 0.0)),
        # (r"\psi", 0, lambda stack, **kwargs: kwargs.get("psi", 0.0)),
        # ("u", 0, lambda stack, **kwargs: kwargs.get("u", 0.0)),
        # ("v", 0, lambda stack, **kwargs: kwargs.get("v", 0.0)),
        # ("x", 0, lambda stack, **kwargs: kwargs.get("x", 0.0)),
        # ("y", 0, lambda stack, **kwargs: kwargs.get("y", 0.0)),
        # (r"\overline{u}_{0}", 0, lambda stack, **kwargs: kwargs.get("u", 0.0)),
        # (r"\overline{u}_{1}", 0, lambda stack, **kwargs: kwargs.get("v", 0.0)),

        (r"\delta_{x_{0}} \frac{\partial \overline{u}_{0}}{\partial x_{0}}", 0, lambda stack, **kwargs: kwargs.get("dudx", 0.0)),
        (r"\delta_{x_{1}} \frac{\partial \overline{u}_{0}}{\partial x_{1}}", 0, lambda stack, **kwargs: kwargs.get("dudy", 0.0)),
        (r"\delta_{x_{1}} \frac{\partial \overline{u}_{1}}{\partial x_{1}}", 0, lambda stack, **kwargs: kwargs.get("dvdy", 0.0)),
        (r"\delta_{x_{0}} \frac{\partial \overline{u}_{1}}{\partial x_{0}}", 0, lambda stack, **kwargs: kwargs.get("dvdx", 0.0)),
        (r"\delta | \nabla \overline{\omega} |", 0, lambda stack, **kwargs: kwargs.get("gw_mag", 0.0)),


        (r"\delta_{x} dx", 1, lambda stack, **kwargs: kwargs.get("dx_func", lambda z: z)(stack[-1])),
        (r"\delta_{y} dy", 1, lambda stack, **kwargs: kwargs.get("dy_func", lambda z: z)(stack[-1])),
        (r"\delta^2 \nabla^2", 1, lambda stack, **kwargs: kwargs.get("lap_func", lambda z: z)(stack[-1])),
        # ("invlap", 1, lambda stack, **kwargs: kwargs.get("invlap_func", lambda z: z)(stack[-1])),
        # ("sqrt", 1, lambda stack, **kwargs: norm(stack[-1], lambda y: torch.sqrt(torch.abs(y)))),
        # ("cos", 1, lambda stack, **kwargs: norm(stack[-1], torch.cos)),
        # ("sin", 1, lambda stack, **kwargs: norm(stack[-1], torch.sin)),
        # ("square", 1, lambda stack, **kwargs: norm(stack[-1], lambda y: y ** 2)),
        # ("cube", 1, lambda stack, **kwargs: norm(stack[-1], lambda y: y ** 3)),
        # ("+", 2, lambda stack, **kwargs: stack[-1] + stack[-2]),
        # ("-", 2, lambda stack, **kwargs: stack[-1] - stack[-2]),
        # ("*", 2, lambda stack, **kwargs: stack[-1] * stack[-2]),
        # ("jacobian", 2, lambda stack, **kwargs: kwargs.get("jac_func", lambda a, b: a * b)(stack[-1], stack[-2])),
        # ("neg", 1, lambda stack, **kwargs: -stack[-1]),
    ]

    tokens = [make_static_token(name, arity, func) for name, arity, func in token_specs]
    return Vocab(tokens=tokens, **_kwargs)


class Evaluator(nn.Module):
    """Callable ``_eval`` backed by the ``qg`` spectral solver."""

    def __init__(self, seed: int = 42, device='cpu', **kwargs):
        super().__init__()

        grid_size = kwargs.get('grid', (1, 1, 64, 64))[-1] # ASSUMES square

        self.device = device

        self.batch = kwargs.get('grid', (1,1,64,64))[0]
        self.test_steps = kwargs.get('test_steps', 1)
        self.train_steps = kwargs.get('train_steps', 1)
        self.eval_steps = kwargs.get('eval_steps', 1)
        self.steps = self.test_steps

        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError('eval_steps must be a positive integer')
        self.eval_rate = kwargs.get('eval_rate', 1)
        if not isinstance(self.eval_rate, int) or self.eval_rate < 1:
            raise ValueError('eval_rate must be a positive integer')

        self.base_pde = kwargs.get('base_PDE', '0.0')
        # self.target_pde = kwargs.get('PDE', None)
        # if self.target_pde is None:
        #     raise ValueError('PDE not found')

        self.target_pde = self.base_pde #+ ' ' + self.target_pde + ' +'
        
        # Use the configuration time step
        self.dt = kwargs.get('dt', 1.0) 
        self.spinup_dt = kwargs.get('spinup_dt', self.dt) 
        self.spinup_T = kwargs.get('spinup_T', 10) 

        self.LES_downsample = kwargs.get('LES_downsample', 4) 

        
        print(f"Target PDE: {self.target_pde}")

        self.param = OmegaConf.create({
            "grid": {
                "Nx": grid_size * self.LES_downsample,
                "Ny": grid_size * self.LES_downsample,
                "Lx": 4 * torch.pi,
                "Ly": 4 * torch.pi,
                "precision": "float32",
                "device": str(self.device), # todo make device stateless instead of passing it around
            },
            "time": {"dt": self.dt, "T": 0.001, "save_rate": 1000},
            "integrator": {"lms": "AB2", "ex": "Euler", "imex": "CN2", "split_bc": False},
            "pde": {
                "mu": 0.0, "nu": 1.025e-04, "B": 0.0, "nv": 1.0,
                "penalty": 0.0, "friction": None, "rossby_radius": None,
                "closure_function": None, "closure": 0.0, "width": None,
                "rpn": self.target_pde, "dealias_linear": True,
            },
            "ic": {
                "function": "randn", "energy": 0.1,
                "wavenumbers": [10.0, 32.0], "seed": seed, "n_batch": self.batch
            },
            "bc": {
                "function": "periodic", "inlet_velocity": 0.0,
                "width": 0.05, "_min": 0.0, "_max": 1.0, "sponge": 0.0
            },
            "flow": None,
            # "forcing": None,
            "forcing": {
                "function": "unscaled_cosine",
                "A": -0.01,
                "B": 1,
                "C": 0,
                "D": 0.01,
                "E": 1,
                "F": 0,
                "G": 0,
                "H": 0,
            }, 
            "mask": None,    

            "fps": 20, "profile": False
        })


        self.base_param = self.param.copy()
        self.base_param.pde.rpn = self.base_pde
        self.base_param.grid.Nx = grid_size
        self.base_param.grid.Ny = grid_size
        # self.base_param.forcing.B = self.param.forcing.B * self.LES_downsample
        # self.base_param.forcing.E = self.param.forcing.E * self.LES_downsample
    
        self.action_config = kwargs.get('action', {})
        self.action_generator = torch.Generator().manual_seed(seed)
        self.build_action = make_action(
                steps=self.steps,
                rate=self.eval_rate,
                tau=self.dt,
                generator=self.action_generator,
                **self.action_config,
            )

        # --- Precompute fixed grid fields ---
        y, x = torch.meshgrid(
            torch.linspace(0, self.base_param.grid.Ly, self.base_param.grid.Ny, device=self.base_param.grid.device),
            torch.linspace(0, self.base_param.grid.Lx, self.base_param.grid.Nx, device=self.base_param.grid.device),
            indexing='ij'
        )
        self.register_buffer("x", x[None,None,...].expand(self.batch, -1, -1, -1))
        self.register_buffer("y", y[None,None,...].expand(self.batch, -1, -1, -1))

        # --- Initial state vorticity ---
        self.random_state()
        self.register_buffer("q", self.q_phys.detach().clone())

        # --- Precompute operators ---
        self.dx_scale = self.base_param.grid.Lx / self.base_param.grid.Nx
        self.dy_scale = self.base_param.grid.Ly / self.base_param.grid.Ny
        self.d2_scale = self.dx_scale**2 + self.dy_scale**2

        print(self.d2_scale)

        # self.dx_func = lambda z: to_physical(self.closed_solver.derivative.dx * (to_spectral(z)))
        # self.dy_func = lambda z: to_physical(self.closed_solver.derivative.dy * (to_spectral(z)))
        # self.lap_func = lambda z: to_physical(self.closed_solver.derivative.laplacian * (to_spectral(z)))
        self.dx_func = lambda z: self.dx_scale * to_physical(self.closed_solver.derivative.dx * (to_spectral(z)))
        self.dy_func = lambda z: self.dy_scale * to_physical(self.closed_solver.derivative.dy * (to_spectral(z)))
        self.lap_func = lambda z: self.d2_scale * to_physical(self.closed_solver.derivative.laplacian * (to_spectral(z)))
        self.invlap_func = lambda z: to_physical(self.closed_solver.derivative.inv_laplacian * (to_spectral(z)))

    def random_state(self):
        """generate random vorticity data"""
        q_phys = 4 * torch.rand(self.batch, 1, self.param.grid.Ny, self.param.grid.Nx, device=self.device) - 2
        # keep the channel axis: the stack reads and writes (B, C, H, W), and
        # the plot's [0, 0] indexes batch and channel to reach the (H, W) field
        # q_phys = self.solver.nn_step(q_phys, n_steps=int(self.spinup_T / self.spinup_dt), dt=self.spinup_dt) # BTCHW
        
        
        # get cloned caches & states
        self.solver = QG(self.param)
        self.base_solver = QG(self.base_param)
        self.closed_solver = QG(self.base_param)

        # we don't clone integrator caches, so operator will have some small-dt spinup error
        # in random_state()
        self.closed_action = self.build_action(QGAction(self.closed_solver, self.dt, self.param.integrator))
 
        # rollout true and unclosed trajectories
        with torch.no_grad():
            target_action = self.build_action(QGAction(self.solver, self.dt, self.param.integrator))
            self.update_target_operator(self.solver)

            # LES
            def down(q):
                return down_spectral(q, self.base_param.grid.Ny, self.base_param.grid.Nx, dealias_fn=self.base_solver.derivative.dealias)

            q_phys = target_action.rollout(q_phys, int(self.spinup_T / self.spinup_dt))
            _q_phys = q_phys[:, -1]
            self.norm = torch.linalg.norm(_q_phys)
            
            
            q_target = target_action.rollout(_q_phys, self.train_steps + self.eval_steps, postprocess=down)
            print(q_target.shape)

            self.q_phys = down(_q_phys)
    

            self._train_target = target_action.sample(q_target[:, :self.train_steps+1])

            self._eval_q = q_target[:, self.train_steps]
            _target = q_target[:,self.train_steps:]
            self._test_target = _target[:,self.test_steps]
            self._target = target_action.sample(_target)
            

            base_action = self.build_action(QGAction(self.base_solver, self.dt, self.param.integrator))
            _base = base_action.rollout(self._eval_q, self.eval_steps)
            self._base = _base[:, -1]
            self._test_base = _base[:,self.test_steps]

        def check(name, x):
            assert torch.isfinite(x).all().item(), f'{name} is not finite, likely CFL violation in spin-up'

        check("spin-up", self.q_phys)
        check("target", self._target)

        self.cache_explicit_opt = self.base_solver.operator
        
    def get_fields(self, state):
        q = to_physical(state.qh)[:,None,...]
        psi = to_physical(state.ph)[:,None,...]
        u = to_physical(state.uh)[:,None,...]
        v = to_physical(state.vh)[:,None,...]
        dqdx = self.dx_scale * to_physical(self.closed_solver.derivative.dx * state.qh)[:,None,...]
        dqdy = self.dy_scale * to_physical(self.closed_solver.derivative.dy * state.qh)[:,None,...]
        return {
            'q': q, 'psi': psi, 'u': u, 'v': v,
            'dudx': self.dx_scale * to_physical(self.closed_solver.derivative.dx * state.uh)[:,None,...],
            'dudy': self.dy_scale * to_physical(self.closed_solver.derivative.dy * state.uh)[:,None,...],
            'dvdx': self.dx_scale * to_physical(self.closed_solver.derivative.dx * state.vh)[:,None,...],
            'dvdy': self.dy_scale * to_physical(self.closed_solver.derivative.dy * state.vh)[:,None,...],
            'dqdx': dqdx,
            'dqdy': dqdy,
            'gw_mag': torch.sqrt(dqdx.pow(2) + dqdy.pow(2) + 1e-15),
        }

    def update_target_operator(self, solver):
        self.solver.int = Integrator(self.param.integrator) # reset integrator

        def wrap(state):
            f = self.base_solver.operator.source(state)
            fields = self.get_fields(state)
            
            # Mixed NGM2 + Leith tensor diffusivity (0.5 weight each; negated for pi = -div(dx, dy))
            oxx = -0.05 * (-fields['dudx'] + fields['gw_mag'])
            oyx =  0.05 * fields['dudy']
            oxy =  0.05 * fields['dvdx']
            oyy = -0.05 * (-fields['dvdy'] + fields['gw_mag'])

            # Diffusive closure (4x4):
            dx = oxx * fields['dqdx'] + oyx * fields['dqdy']
            dy = oxy * fields['dqdx'] + oyy * fields['dqdy']
            pi = - (self.dx_func(dx) + self.dy_func(dy))[:,0]

            pi_h = self.solver.derivative.dealias(to_spectral(pi))

            # print('fffff;', [x.shape for x in fields.values()], pi_h.shape, f.shape)
            assert pi_h.shape == f.shape

            return f + pi_h

        self.solver.operator.source = wrap

    def update_operator(self, solver, closure, kwargs):
        self.closed_solver.int = Integrator(self.param.integrator) # reset integrator

        def wrap(state):
            f = self.cache_explicit_opt.source(state)
            fields = self.get_fields(state)
            outs = closure(
                **fields,
                x=self.x, y=self.y,
                dx_func=self.dx_func, dy_func=self.dy_func,
                lap_func=self.lap_func, invlap_func=self.invlap_func, **kwargs
            )
            # [:,0,:,:] #* self.dt # BHW, (v-pred ~= NN x-pred * dt) rather than (v-pred cond. on dt) # or instead just rescale learning rate...
            # pi_h = self.closed_solver.derivative.dealias(to_spectral(pi))
            outs = to_physical(self.closed_solver.derivative.dealias(to_spectral(outs)))

            # Diffusive closure (4x4):
            dx = outs[:,0,...] * fields['dqdx'][:,0] + outs[:,1,...] * fields['dqdy'][:,0]
            dy = outs[:,2,...] * fields['dqdx'][:,0] + outs[:,3,...] * fields['dqdy'][:,0]
            pi = - (self.dx_func(dx) + self.dy_func(dy))

            pi_h = self.closed_solver.derivative.dealias(to_spectral(pi))

            # print('fffff;', [x.shape for x in fields.values()], pi_h.shape, f.shape)
            assert pi_h.shape == f.shape

            return f + pi_h

        solver.operator.source = wrap

    @property
    def target(self) -> torch.Tensor:
        return self._target

    def __call__(self, closure, _eval=False, steps=None, limit=False, **kwargs):
        with torch.no_grad():
            self.update_operator(self.closed_solver, closure, kwargs)
            steps = (steps or self.eval_steps)
            if limit:
                steps = min(steps, 100)
            # print("eval", self._eval_q.shape)
            return self.closed_action.sample(self.closed_action.rollout(self._eval_q, steps))

    def loss(self, closure, **kwargs):
        self.update_operator(self.closed_solver, closure, kwargs)
        # print("klz", self.q_phys.shape, self._train_target.shape)

        return self.closed_action(self.q_phys.detach(), self._train_target)

    def metric(self, y_hat, y):
        L = y_hat.shape[1]
        return F.mse_loss(y_hat, y[:,:L])

    def plot(self, y_hat_hard, y_hat_soft, y, iter, limit):
        y_hat_hard, y_hat_soft = (v[:, -1] for v in (y_hat_hard, y_hat_soft))  # final time

        if limit:
            base_2d = self._test_base.detach().cpu()[0, 0]
            dns_2d = self._test_target.detach().cpu()[0, 0]
        else:
            base_2d = self._base.detach().cpu()[0, 0]
            dns_2d = y[:,-1].detach().cpu()[0, 0]

        soft_2d = y_hat_soft.detach().cpu()[0, 0]
        hard_2d = y_hat_hard.detach().cpu()[0, 0]

        panels = [
            (f"Base ω ({self.steps}-step ULES)", base_2d),
            # ("soft closed ω (LES)", soft_2d),
            # ("hard closed ω (LES)", hard_2d),
            ("closed ω (LES)", hard_2d),
            ("DNS ω", dns_2d),
            ("y - base", dns_2d - base_2d),
            # ("soft closure only (signal)", soft_2d - base_2d),
            # ("hard closure only (signal)", hard_2d - base_2d),
            ("closure only (signal)", hard_2d - base_2d),
            # ("soft closure err", soft_2d - dns_2d),
            ("closure err", soft_2d - dns_2d),
        ]

        fig, axs = plt.subplots(2, 3, figsize=(20, 10))
        for ax, (title, arr) in zip(axs.flat, panels):
            lim = float(arr.abs().max().item()) or 1.0
            im = ax.imshow(arr, cmap=draw.cmap, vmin=-lim, vmax=lim)
            ax.set_title(title)
            fig.colorbar(im, ax=ax)

        plt.suptitle(f"a-posteriori multi-step closure at it={iter} for {self.target_pde}")
        plt.tight_layout()
        plt.savefig(f"y_hat_{iter}.png")
        plt.close(fig)

        del y_hat_hard, y_hat_soft
        torch.cuda.empty_cache()