from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F


class Action(ABC):
    def __init__(self, step, steps, rate, tau):
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        if not isinstance(rate, int) or rate < 1:
            raise ValueError("rate must be a positive integer")
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.step = step
        self.steps = steps
        self.rate = rate
        self.tau = tau

    def rollout(self, initial, steps=None):
        frames = [initial[:, None]]
        q = initial
        n0 = torch.linalg.norm(q)
        for _ in range(self.steps if steps is None else steps):
            q = self.step(q)
            
            if torch.linalg.norm(q) > 20 * n0:
                q = F.tanh(q) # clamp

            frames.append(q[:, None])
        return torch.cat(frames, dim=1)

    def sample(self, trajectory):
        return trajectory[:, ::self.rate]

    def mse(self, prediction, target):
        return F.mse_loss(prediction, target)

    @abstractmethod
    def __call__(self, initial, target):
        pass
