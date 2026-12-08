import torch

from qg.solver.integrator import Integrator
from qg.solver.opt.basis import _state, to_spectral


class QGAction:
    def __init__(self, solver, dt, config=None):
        self.solver = solver
        self.dt = dt
        self.config = config

    def reset(self):
        if self.config is None:
            self.solver.reset()
        else:
            self.solver.int = Integrator(self.config)

    @staticmethod
    def advance(solver, q, dt):
        # the solver reads ``(B, H, W)`` vorticity; the stack's interface is
        # ``(B, C, H, W)``, so the channel axis is dropped at the boundary and
        # restored on the way out rather than lost for the whole pipeline
        channels = q.dim() == 4
        state = _state(to_spectral(q[:, 0] if channels else q), dt,
                       solver.derivative, flow=solver.flow)
        print('\n',state.qh.shape)
        solver.step(state)
        out = q[:, 0] #state._out()
        print('\nadv', q.shape, out.shape)
        return out[:, None] if channels else out

    def step(self, q):
        return self.advance(self.solver, q, self.dt)

    def rev_step(self, q):
        return self.advance(self.solver, q, -self.dt)
