import torch
from .base import Action

class BPTT_Batch(Action):
    def __init__(self, step, steps, rate, tau, n_batch=4, batch_frames=2):
        super().__init__(step=step, steps=steps, rate=rate, tau=tau)
        self.n_batch = n_batch
        self.batch_frames = batch_frames

    def __call__(self, initial, target):
        
        B = target.shape[0]
        nt = target.shape[1] # number of avail. times
        space = target.shape[2:]

        t = torch.randint(nt - self.batch_frames, (self.n_batch,))
        x0 = target[:, t].detach().reshape(B * self.n_batch, *space) # B, 1, ... -> B, B', ... -> BxB', ...
        print(x0.shape)

        a = self.rollout(x0, self.rate * self.batch_frames)
        b = torch.cat([target[:, ti+1:ti+self.batch_frames+1] for ti in t], dim=0)

        # no need to reset as long as eval does it since we only call rollout once
        # already sampled, removing start point
        a = self.sample(a)[:,1:]
        assert a.shape == b.shape, f'{a.shape} {b.shape}'
        return self.mse(a, b)


        
        # nt = target.shape[1] # number of avail. times

        # t = torch.randint(nt - self.batch_frames, (1,)).item()
        # x0 = target[:, t].detach()

        # a = self.rollout(x0, self.rate * self.batch_frames)
        # b = target[:, t+1:t+self.batch_frames+1]

        # # no need to reset as long as eval does it since we only call rollout once
        # # already sampled, removing start point
        # a = self.sample(a)[:,1:]
        # return self.mse(a, b)
