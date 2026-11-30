from .base import Action


class BPTT(Action):
    def __call__(self, initial, target):
        return self.mse(self.sample(self.rollout(initial)), self.sample(target))
