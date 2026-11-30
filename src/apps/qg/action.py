import torch

from qg.solver.integrator import Integrator
from qg.solver.opt.basis import _state, to_spectral


class QGAction:
    def __init__(self, solver, base_solver, dt, config=None):
        self.solver = solver
        self.base_solver = base_solver
        self.dt = dt
        self.config = config

    def reset(self):
        if self.config is None:
            self.solver.reset()
            self.base_solver.reset()
        else:
            self.solver.int = Integrator(self.config)
            self.base_solver.int = Integrator(self.config)

    @staticmethod
    def advance(solver, q, dt):
        state = _state(to_spectral(q), dt, solver.derivative, flow=solver.flow)
        solver.step(state)
        return state._out()

    def step(self, q):
        return self.advance(self.solver, q, self.dt)

    def trajectory(self, q, n_steps):
        frames = [q[:, None]]
        for _ in range(n_steps):
            q = self.step(q)
            frames.append(q[:, None])
        return torch.cat(frames, dim=1)

    def residual(self, q):
        self.reset()
        with torch.no_grad():
            base = self.advance(self.base_solver, q, self.dt)
        return self.step(q) - base
