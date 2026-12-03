from .base import Action


class BPTT(Action):
    def __call__(self, initial, target):
        a = self.rollout(initial)
        b = target # already sampled
        print(a.shape, b.shape)
        return self.mse(self.sample(a), b)

