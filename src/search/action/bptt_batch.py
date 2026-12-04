import torch
from .base import Action

import logging
logger = logging.getLogger(__name__)

class BPTT_Batch(Action):
    def __init__(self, step, steps, rate, tau, batch_frames=2):
        super().__init__(step=step, steps=steps, rate=rate, tau=tau)
        self.batch_frames = batch_frames

    def __call__(self, initial, target):
        
        nt = target.shape[1] # number of avail. times

        t = torch.randint(nt - self.batch_frames, (1,)).item()
        x0 = target[:, t].detach()

        a = self.rollout(x0, self.rate * self.batch_frames)
        b = target[:, t+1:t+self.batch_frames+1]

        logger.info("t =", t)
        logger.info("finite x0, target:", torch.isfinite(x0).all().item(), torch.isfinite(target).all().item())
        logger.info("matches initial:", x0.shape == initial.shape and torch.allclose(initial, target[:, 0]))
        # max |value| at each solver step
        logger.info(a.detach().transpose(0, 1).flatten(1).abs().amax(1))

        # no need to reset as long as eval does it since we only call rollout once
        # already sampled, removing start point
        a = self.sample(a)[:,1:]
        return self.mse(a, b)

