from .base import Action


class BPTT(Action):
    def __call__(self, initial, target):
        # return self.mse(self.sample(self.rollout(initial)), self.sample(target))
        a = self.sample(self.rollout(initial))
        b = self.sample(target)
        print(a.shape, b.shape)
        return self.mse(a, b)

