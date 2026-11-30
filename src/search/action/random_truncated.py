import torch

from .base import Action
from .truncated import TruncatedBPTT


class RandomTruncatedBPTT(Action):
    def retained(self):
        return int(torch.randint(1, self.steps, ()).item())

    def __call__(self, initial, target):
        action = TruncatedBPTT(self.step, self.steps, self.rate, self.tau, self.retained())
        return action(initial, target)
