import torch
import torch.nn.functional as F

from .base import Action


class Adjoint(Action):
    def __init__(self, step, steps, rate, tau, reverse_step=None):
        super().__init__(step=step, steps=steps, rate=rate, tau=tau)
        self.reverse_step = reverse_step

    def _backward_step(self, q_next):
        if self.reverse_step is not None:
            return self.reverse_step(q_next)
        return self.step(q_next, -self.tau)

    def _loss_grad_at(self, q_k, target_k, total_elems):
        pred = q_k.detach().requires_grad_(True)
        loss = F.mse_loss(pred, target_k, reduction="sum")
        (grad_q,) = torch.autograd.grad(loss, pred)
        return grad_q / total_elems

    def __call__(self, initial, target):
        with torch.no_grad():
            traj = self.rollout(initial)

        sampled_indices = list(range(0, traj.shape[1], self.rate))
        loss_value = self.mse(traj[:, sampled_indices], target).detach()
        index_to_sample_pos = {
            traj_idx: sample_pos for sample_pos, traj_idx in enumerate(sampled_indices)
        }
        total_elems = float(target.numel())

        q_next = traj[:, -1]
        lam = torch.zeros_like(q_next)

        if self.steps in index_to_sample_pos:
            pos = index_to_sample_pos[self.steps]
            lam = lam + self._loss_grad_at(q_next, target[:, pos], total_elems)

        param_grads = {}
        params = [p for p in getattr(self.step, "parameters", lambda: [])() if p.requires_grad]

        for k in range(self.steps - 1, -1, -1):
            with torch.no_grad():
                q_k = self._backward_step(q_next)

            q_in = q_k.detach().requires_grad_(True)
            q_out = self.step(q_in)

            vjp_outputs = torch.autograd.grad(
                outputs=q_out,
                inputs=[q_in, *params],
                grad_outputs=lam,
                allow_unused=True,
            )
            grad_q_k = vjp_outputs[0]
            grad_params = vjp_outputs[1:]

            for p, gp in zip(params, grad_params):
                if gp is not None:
                    param_grads[p] = param_grads.get(p, 0) + gp

            lam = grad_q_k if grad_q_k is not None else torch.zeros_like(q_k)

            if k in index_to_sample_pos:
                pos = index_to_sample_pos[k]
                lam = lam + self._loss_grad_at(q_k, target[:, pos], total_elems)

            q_next = q_k

        for p, gp in param_grads.items():
            p.grad = gp if p.grad is None else p.grad + gp

        if initial.requires_grad:
            return loss_value + (initial * lam.detach()).sum() - (initial.detach() * lam.detach()).sum()
        return loss_value