import torch
import torch.nn.functional as F

from .base import Action


class Adjoint(Action):
    def __init__(self, step, steps, rate, tau, rev_step=None):
        super().__init__(step=step, steps=steps, rate=rate, tau=tau)
        self.rev_step = rev_step

    def _loss_grad_at(self, q_k, target_k, total_elems):
        pred = q_k.detach().requires_grad_(True)
        loss = F.mse_loss(pred, target_k, reduction="sum")
        (grad_q,) = torch.autograd.grad(loss, pred)
        return grad_q / total_elems

    def _recompute_state(self, initial, k, q_next=None):
        if self.rev_step is not None and q_next is not None:
            return self.rev_step(q_next)
        if q_next is not None:
            try:
                return self.step(q_next, -self.tau)
            except TypeError:
                pass
        q = initial
        for _ in range(k):
            q = self.step(q)
        return q

    def __call__(self, initial, target):
        total_elems = float(target.numel())
        sampled_set = set(range(0, self.steps + 1, self.rate))
        sample_pos_map = {
            step_idx: pos for pos, step_idx in enumerate(range(0, self.steps + 1, self.rate))
        }

        loss_sum = torch.zeros((), device=initial.device, dtype=initial.dtype)
        q = initial
        with torch.no_grad():
            if 0 in sampled_set:
                loss_sum = loss_sum + F.mse_loss(
                    q, target[:, sample_pos_map[0]], reduction="sum"
                )
            for k in range(1, self.steps + 1):
                q = self.step(q)
                if k in sampled_set:
                    loss_sum = loss_sum + F.mse_loss(
                        q, target[:, sample_pos_map[k]], reduction="sum"
                    )

        loss_value = (loss_sum / total_elems).detach()

        q_next = q
        lam = torch.zeros_like(q_next)

        if self.steps in sample_pos_map:
            pos = sample_pos_map[self.steps]
            lam = lam + self._loss_grad_at(q_next, target[:, pos], total_elems)

        param_grads = {}
        params = [p for p in getattr(self.step, "parameters", lambda: [])() if p.requires_grad]

        for k in range(self.steps - 1, -1, -1):
            with torch.no_grad():
                q_k = self._recompute_state(initial, k, q_next=q_next)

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

            if k in sample_pos_map:
                pos = sample_pos_map[k]
                lam = lam + self._loss_grad_at(q_k, target[:, pos], total_elems)

            q_next = q_k

        for p, gp in param_grads.items():
            p.grad = gp if p.grad is None else p.grad + gp

        if initial.requires_grad:
            return loss_value + (initial * lam.detach()).sum() - (initial.detach() * lam.detach()).sum()
        return loss_value