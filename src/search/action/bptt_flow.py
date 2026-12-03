from .base import Action


class BPTT_Flow(Action):
    def __call__(self, initial, target):
        num_samples = self.steps // self.rate
        mse = torch.zeros((), device=initial.device, dtype=initial.dtype)
        for k in range(1, num_samples + 1):
            step_idx = k * self.rate
            with torch.no_grad():
                q_prev = self.rollout(initial, step_idx - 1)[:, -1].detach()
            q_curr = self.rollout(q_prev, 1)[:, -1]
            mse = mse + self.mse(q_curr, target[:, k])
        return mse

