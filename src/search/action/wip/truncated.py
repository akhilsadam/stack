import torch

from .base import Action


class TruncatedBPTT(Action):
    def __init__(self, step, steps, rate, tau, truncate=1):
        super().__init__(step, steps, rate, tau)
        if not isinstance(truncate, int) or not 1 <= truncate < steps:
            raise ValueError("truncate must be in [1, steps)")
        self.truncate = truncate

    def __call__(self, initial, target):
        prefix = self.steps - self.truncate
        with torch.no_grad():
            history = self.rollout(initial, prefix)
        q = history[:, -1]
        prediction = torch.cat([history[:, :-1], self.rollout(q, self.truncate)], dim=1)
        return self.mse(self.sample(prediction), self.sample(target))
