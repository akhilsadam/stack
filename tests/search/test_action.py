import pytest
import torch

from search.action import Adjoint, BPTT, FlowMatching, RandomTruncatedBPTT, SMT, TruncatedBPTT


def sequence(values):
    return torch.tensor(values, dtype=torch.float64).reshape(-1, 1, 1, 1)[None]


def frames(values):
    return torch.tensor(values, dtype=torch.float64).reshape(-1, 1, 1, 1)


def target():
    return sequence([0, 1, 2, 3, 4])


def test_bptt_rollout_samples_initial_and_every_transition():
    action = BPTT(lambda q: q + 1, steps=4, rate=2, tau=0.5)
    torch.testing.assert_close(action(frames([0]), target()), torch.tensor(0.0, dtype=torch.float64))


def test_bptt_gradients_connect_every_sampled_frame():
    weight = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    action = BPTT(lambda q: q * weight, steps=3, rate=1, tau=1.0)
    action(frames([1]), sequence([0, 3, 5, 9])).backward()
    assert weight.grad == pytest.approx(-8.5)


def test_truncated_bptt_detaches_prefix_without_changing_values():
    full_weight = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    truncated_weight = full_weight.detach().clone().requires_grad_()
    initial, expected = frames([1]), sequence([0, 3, 5, 9])
    full = BPTT(lambda q: q * full_weight, steps=3, rate=1, tau=1.0)
    truncated = TruncatedBPTT(lambda q: q * truncated_weight, steps=3, rate=1, tau=1.0, truncate=1)
    full_prediction = full.sample(full.rollout(initial))
    truncated_prediction = truncated.sample(truncated.rollout(initial))
    torch.testing.assert_close(full_prediction, truncated_prediction)
    truncated(initial, expected).backward()
    assert truncated_weight.grad == pytest.approx(-2.0)


def test_random_truncation_respects_retained_step_bounds():
    action = RandomTruncatedBPTT(lambda q: q, steps=4, rate=1, tau=1.0)
    assert all(1 <= action.retained() <= 3 for _ in range(20))


def test_flow_mixes_clean_and_detached_rollout_at_the_same_time():
    weight = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    calls = []

    def residual(q):
        calls.append(q.detach().clone())
        return q * weight

    action = FlowMatching(
        lambda q: q * 10, residual, steps=2, rate=1, tau=0.5,
        batch=2, drift=1.0,
        indices=lambda n: torch.arange(n),
        alphas=lambda shape: torch.full(shape, 0.25),
    )
    initial = frames([0])
    target = sequence([0, 1, 3])
    loss = action(initial, target)
    torch.testing.assert_close(calls[0], frames([0, 0.75]))
    torch.testing.assert_close(action.target_velocity, torch.tensor([2., 4.], dtype=torch.float64).reshape(2, 1, 1, 1))
    loss.backward()
    assert weight.grad == pytest.approx(-1.5)
    assert all(not q.requires_grad for q in action.noisy)


def test_flow_drift_zero_keeps_clean_inputs_and_clamps_batch():
    calls = []
    action = FlowMatching(
        lambda q: q * 10, lambda q: calls.append(q) or q,
        steps=3, rate=1, tau=1.0, batch=20, drift=0.0,
        indices=lambda n: torch.arange(n),
        alphas=lambda shape: torch.full(shape, 0.5),
    )
    _ = action(frames([0]), sequence([0, 1, 3, 6]))
    assert len(calls) == 1
    torch.testing.assert_close(calls[0], frames([0, 1, 3]))


def test_module_registry_uses_defaults_and_app_overrides():
    from types import SimpleNamespace
    from search.action import make_action

    adapter = SimpleNamespace(step=lambda q: q + 1, residual=lambda q: q)
    action = make_action(adapter, steps=4, rate=1, tau=1.0, name="truncated", truncate=2)
    assert isinstance(action, TruncatedBPTT)
    assert action.truncate == 2
    torch.testing.assert_close(action(frames([0]), target()), torch.tensor(0.0, dtype=torch.float64))


def test_module_registry_builds_flow_with_default_drift():
    from types import SimpleNamespace
    from search.action import make_action

    adapter = SimpleNamespace(step=lambda q: q, residual=lambda q: q)
    action = make_action(adapter, steps=1, rate=1, tau=1.0, name="flow")
    assert isinstance(action, FlowMatching)
    assert action.drift == 1.0


@pytest.mark.parametrize("method", [Adjoint, SMT])
def test_deferred_actions_fail_explicitly(method):
    with pytest.raises(NotImplementedError):
        method(lambda q: q, steps=1, rate=1, tau=1.0)
