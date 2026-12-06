import torch
from .base import Action

# teacher forced forward wind
class BPTT_TFwind(Action):
    def __init__(self, step, steps, rate, tau, n_batch=4, batch_frames=2, rev_step=None, reset=None):
        super().__init__(step=step, steps=steps, rate=rate, tau=tau)
        self.rev_step = rev_step
        self.reset_int = reset
        self.n_batch = n_batch
        self.batch_frames = batch_frames

    def __call__(self, initial, target):
        
        B = target.shape[0]
        nt = target.shape[1] # number of avail. times
        space = target.shape[2:]

        t = torch.randint(nt - self.batch_frames, (self.n_batch,))
        B2 = B * self.n_batch
        x0 = target[:, t].detach().reshape(B2, *space) # B, 1, ... -> B, B', ... -> BxB', ...

        ### a-between teacher forced (restarts) rollout

        self.reset_int()

        ### a posteriori student rollout
        a = self.rollout(x0, self.rate * self.batch_frames) # B T ...
        b = torch.cat([target[:, ti:ti+self.batch_frames+1] for ti in t], dim=0) # B T//R ...   

        # need to reset imex
        self.reset_int()

        # revstep b:
        TR = b.shape[1]
        b_flat = b.reshape(B2 * TR, *space)
        b_traj = [b_flat]
        
        for _ in range(self.rate): # include init endpoint
            b_flat = self.rev_step(b_flat)
            b_traj = [b_flat, *b_traj]

        b = torch.cat(b_traj,dim=1).reshape(B2, -1, *space)
        
        assert a.shape == b.shape, f'{a.shape} {b.shape}'
        apost = self.mse(a, b)

        ### a priori

        self.reset_int()
        ap = b[:,:-1,...].reshape(-1, *space)
        ap = self.step(ap)
        bp = b[:,1:,...].reshape(-1, *space)
        apri = self.mse(ap, bp)

        return apost + apri


        
        # nt = target.shape[1] # number of avail. times

        # t = torch.randint(nt - self.batch_frames, (1,)).item()
        # x0 = target[:, t].detach()

        # a = self.rollout(x0, self.rate * self.batch_frames)
        # b = target[:, t+1:t+self.batch_frames+1]

        # # no need to reset as long as eval does it since we only call rollout once
        # # already sampled, removing start point
        # a = self.sample(a)[:,1:]
        # return self.mse(a, b)
