import torch

from .base import Action


class FlowMatching(Action):
    def __init__(self, step, residual, steps, rate, tau, batch=None, drift=1.0,
                 generator=None, indices=None, alphas=None):
        super().__init__(step, steps, rate, tau)
        self.residual = residual
        self.batch = batch or steps
        if not isinstance(self.batch, int) or self.batch < 1:
            raise ValueError("batch must be a positive integer")
        self.drift = drift
        self.generator = generator
        self.indices = indices
        self.alphas = alphas
        self.noisy = None

    def select(self, target):
        available = torch.arange(self.steps, device=target.device)[::self.rate]
        if len(available) < 1:
            raise ValueError("flow requires at least one sampled transition")
        indices = available
        count = min(self.batch, len(indices))
        if self.indices is not None:
            selected = self.indices(len(indices))
        else:
            selected = torch.randperm(len(indices), generator=self.generator)[:count]
        return indices[selected]

    def mix(self, clean, noisy, count):
        if self.alphas is not None:
            alpha = self.alphas((count,)).to(clean)
        else:
            alpha = torch.rand(count, generator=self.generator).to(clean)
        return clean + self.drift * alpha[:, None, None, None] * (noisy - clean)

    def transition_states(self, trajectory, indices):
        return trajectory[:, indices].transpose(0, 1).flatten(0, 1)

    def __call__(self, initial, target):
        indices = self.select(target)
        clean = self.transition_states(target, indices)
        clean_next = self.transition_states(target, indices + 1)
        with torch.no_grad():
            noisy = self.rollout(initial)
            self.noisy = self.transition_states(noisy, indices)
        mixed = self.mix(clean, self.noisy, len(indices))
        velocity = self.residual(mixed) / self.tau
        target_velocity = (clean_next - clean) / self.tau
        self.target_velocity = target_velocity
        return self.mse(velocity, target_velocity)
