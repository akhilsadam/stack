"""The QG evaluator keeps the channel axis end to end.

The stack reads and writes ``(B, C, H, W)`` -- ``update_operator``'s ``wrap``
already does ``closure(...)[:, 0, :, :]`` -- so the evaluator's own fields and
rollouts must carry that axis too.  Dropping it (``nn_step(...)[:, :, 0]``)
left ``_base`` as ``(B, H, W)`` and the plot's ``[0, 0]`` then indexed a single
row, crashing ``imshow`` with ``Invalid shape (64,) for image data``.
"""

import torch


def test_qg_action_trajectory_preserves_the_channel_axis():
    from apps.qg.action import QGAction

    class Identity(QGAction):
        """A solver-free action: the trajectory is the field, repeated."""
        def __init__(self):
            pass
        def step(self, q):
            return q

    q = torch.randn(2, 1, 8, 8)  # B C H W
    trajectory = Identity().trajectory(q, 3)
    assert trajectory.shape == (2, 4, 1, 8, 8), trajectory.shape


def test_qg_action_advance_round_trips_the_channel_axis():
    """The solver reads BHW; the action must hand it that and restore BCHW."""
    from apps.qg.action import QGAction

    seen = []

    class FakeSolver:
        derivative = None
        flow = None
        def step(self, state):
            seen.append(tuple(state._qh.shape))

    class FakeState:
        def __init__(self, qh):
            self._qh = qh
        def _out(self):
            # the spectral transform loses the last axis's length, so the fake
            # restores it explicitly -- the real solver's grid is fixed
            return torch.fft.irfftn(self._qh, s=(8, 8), dim=(-2, -1),
                                    norm="forward")

    import apps.qg.action as module
    original = module._state
    module._state = lambda qh, dt, derivative, flow=None: FakeState(qh)
    try:
        q = torch.randn(2, 1, 8, 8)
        out = QGAction.advance(FakeSolver(), q, 1.0)
    finally:
        module._state = original
    assert out.shape == q.shape, out.shape
    # the solver itself saw the field without the channel axis
    assert seen and len(seen[0]) == 3, seen
