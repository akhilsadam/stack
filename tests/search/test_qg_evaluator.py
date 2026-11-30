import torch

from apps.qg_apost_bkm._eval import Evaluator


def test_flow_training_loss_is_separate_from_full_rollout_metric():
    evaluator = object.__new__(Evaluator)
    evaluator.action_name = 'flow'
    evaluator.action = lambda initial, target: torch.tensor(3.0)
    evaluator.q_phys = torch.zeros(1, 1, 4, 4)
    evaluator._target = torch.ones(1, 2, 1, 4, 4)
    evaluator._base = torch.zeros(1, 1, 4, 4)
    evaluator.closed_solver = None
    evaluator.update_operator = lambda *args: None
    evaluator.make_action = lambda: evaluator.action

    training = evaluator(lambda: None)
    assert evaluator.metric(training, evaluator.target).item() == 3.0

    evaluator.full_rollout = lambda: torch.zeros(1, 2, 1, 4, 4)
    testing = evaluator(lambda: None, _eval=True)
    assert isinstance(testing, torch.Tensor)
    assert evaluator.metric(testing, evaluator.target).item() == 1.0
