from .base import Action


class BPTT(Action):
    def __call__(self, initial, target):
        return self.sample(self.rollout(initial)), self.sample(target)
