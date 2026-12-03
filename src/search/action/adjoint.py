import torch
import torch.nn.functional as F

from .base import Action


class Adjoint(Action):
    def __init__(self, step, steps, rate, tau, reverse_step):
        super().__init__(step=step, steps=steps, rate=rate, tau=tau)
        self.reverse_step = reverse_step

    def _loss_grad_at(self, q_k, target_k):
        pred = q_k.detach().requires_grad_(True)
        loss = F.mse_loss(pred, target_k, reduction="sum")
        (grad_q,) = torch.autograd.grad(loss, pred)
        # Scale by 1 / total numel so gradients match F.mse_loss(..., reduction="mean")
        scale = 1.0 / target_k.numel()
        # Note: if `target` has shape (B, T_sampled, ...), scale by 1 / target.numel()
        return grad_q * scale

    def __call__(self, initial, target):
        # Forward rollout without building a huge graph
        with torch.no_grad():
            traj = self.rollout(initial)  # (B, steps + 1, ...)

        sampled_indices = list(range(0, traj.shape[1], self.rate))
        sampled_preds = traj[:, sampled_indices]
        loss_value = self.mse(sampled_preds, target).detach()

        index_to_sample_pos = {
            traj_idx: sample_pos for sample_pos, traj_idx in enumerate(sampled_indices)
        }
        total_elems = target.numel()

        # Backward adjoint pass from T down to 0
        q_next = traj[:, -1]
        lam = torch.zeros_like(q_next)

        if self.steps in index_to_sample_pos:
            pos = index_to_sample_pos[self.steps]
            lam = lam + self._loss_grad_at(q_next, target[:, pos]) * (
                target[:, pos].numel() / total_elems
            )

        param_grads = {}

        for k in range(self.steps - 1, -1, -1):
            with torch.no_grad():
                q_k = self.reverse_step(q_next)

            q_in = q_k.detach().requires_grad_(True)
            q_out = self.step(q_in)

            # Collect differentiable parameters on `self.step` if it's an nn.Module
            params = [p for p in getattr(self.step, "parameters", lambda: [])() if p.requires_grad]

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
                g_k = self._loss_grad_at(q_k, target[:, pos]) * (
                    target[:, pos].numel() / total_elems
                )
                lam = lam + g_k

            q_next = q_k

        # Attach parameter gradients if `self.step` has parameters
        for p, gp in param_grads.items():
            p.grad = gp if p.grad is None else p.grad + gp

        # Return a tensor with `.backward()` wired to `lam` wrt `initial` if needed,
        # or a scalar loss tensor carrying the adjoint gradient on `initial`.
        init_req = initial.requires_grad
        if init_req:
            # Trick: tie scalar loss to `initial` via dot product with `lam` in backward
            out = loss_value + (initial * lam.detach()).sum() - (initial.detach() * lam.detach()).sum()
            return out
        return loss_value