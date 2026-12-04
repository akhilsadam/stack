from .base import Action
import torch

class BPTT_Flow(Action):
    def __call__(self, initial, target):
        num_samples = self.steps // self.rate
        mse = 0.0

        q = initial
        for k in range(1, num_samples + 1):
            with torch.no_grad():
                q = self.rollout(q, self.rate - 1)[:, -1].detach()
            q = self.step(q)
            mse = mse + self.mse(q, target[:, k])
        return mse