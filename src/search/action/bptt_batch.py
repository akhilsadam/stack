import torch
from .base import Action


class BPTT_Batch(Action):
    def __init__(self, step, steps, rate, tau, batch_frames=2):
        super().__init__(step=step, steps=steps, rate=rate, tau=tau)
        self.batch_frames = batch_frames

    def __call__(self, initial, target):
        
        nt = target.shape[1] # number of avail. times

        t = torch.randint(nt - self.batch_frames - 1, (1,)).item()
        a = self.rollout(target[:,t].detach(), self.rate * self.batch_frames)
        # no need to reset as long as eval does it since we only call rollout once
        b = target[:,t:t+self.batch_frames+ 1] # already sampled, includes start point
        print(a.shape, b.shape, self.sample(a).shape)

        return self.mse(self.sample(a), b)

