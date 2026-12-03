from .base import Action


class BPTT_Flow(Action):
    def __call__(self, initial, target):
        sets = self.steps // self.rate
        mse = 0.0
        for set in range(self.rate):
            with torch.no_grad():
                q = self.rollout(initial, sets-1).detach()
            # one step grad
            q = self.rollout(q[:,-1], 1)
            mse = mse + self.mse(q[:,-1], target[:,set])
            
        return mse

