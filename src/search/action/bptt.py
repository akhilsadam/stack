from .base import Action


class BPTT(Action):
    def __call__(self, initial, target):
        # return self.mse(self.sample(self.rollout(initial)), self.sample(target))
        a = self.rollout(initial)
        b = target
        print(a.shape, b.shape)
        return self.mse(self.sample(a), self.sample(b))

