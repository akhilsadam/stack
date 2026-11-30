import pytest
import torch
from types import SimpleNamespace

import apps.qg.action as qg_action


class State:
    def __init__(self, q):
        self.qh = q

    def update_t(self):
        pass

    def _out(self):
        return self.qh


qg_action._state = lambda q, dt, derivative, flow: State(q)
qg_action.to_spectral = lambda q: q
QGAction = qg_action.QGAction


class Derivative:
    pass


class FakeSolver:
    def __init__(self, coefficient=1.0):
        self.derivative = Derivative()
        self.flow = None
        self.coefficient = coefficient
        self.resets = 0
        self.cache = 0.0
        self.int = None

    def reset(self):
        self.resets += 1
        self.cache = 0.0

    def step(self, state):
        state.qh = self.coefficient * state.qh + self.cache
        self.cache = state.qh
        state.update_t()


def state(q, dt, derivative, flow):
    return type('State', (), {
        'qh': q,
        'update_t': lambda self: None,
        '_out': lambda self: self.qh,
    })()


def test_qg_adapter_isolates_closure_and_resets_teacher_forced_steps():
    weight = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    solver = FakeSolver(weight)
    base = FakeSolver(1.0)
    adapter = QGAction(solver, base, dt=0.5, config=SimpleNamespace(lms='AB2', ex='Euler', imex='CN2'))
    q = torch.ones(2, 1, 1, 1, dtype=torch.float64)
    residual = adapter.residual(q)
    torch.testing.assert_close(residual, q * (weight - 1))
    assert solver.int is not None and base.int is not None
    residual.sum().backward()
    assert weight.grad == pytest.approx(2.0)


def test_qg_adapter_rollout_matches_solver_transitions():
    solver, base = FakeSolver(2.0), FakeSolver(1.0)
    adapter = QGAction(solver, base, dt=1.0)
    q = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    result = adapter.trajectory(q, 2)
    torch.testing.assert_close(result, torch.tensor([1., 2., 6.], dtype=torch.float64).reshape(1, 3, 1, 1, 1))


def test_base_only_adapter_has_zero_residual():
    adapter = QGAction(FakeSolver(1.0), FakeSolver(1.0), dt=1.0)
    q = torch.ones(1, 1, 1, 1, dtype=torch.float64)
    torch.testing.assert_close(adapter.residual(q), torch.zeros_like(q))
