# Black-box solver actions

An **action** is a reusable transition from which training losses construct trajectories, in the least-action sense. `search/action` depends only on PyTorch and black-box `step(state) -> state` callables. QG spectral states, integrator caches, and closure installation remain in `apps/qg/action.py` and `apps/qg_apost_bkm/_eval.py`.

## Contract and configuration

States are `(B,C,H,W)` tensors. Rollouts are `(B,T,C,H,W)` tensors containing the initial frame plus `eval_steps` transitions. `eval_rate` selects frames `0::eval_rate`.

```yaml
eval_steps: 4
eval_rate: 1
action:
  name: bptt
```

- `bptt` differentiates every solver transition and uses sampled sequence MSE. This is the default.
- `truncated` differentiates the final `truncate` transitions and computes the earlier prefix without gradients. The valid range is `1 <= truncate < eval_steps`.
- `random_truncated` samples that retained final-transition count uniformly from the same range.

`search/action/config.yaml` supplies defaults. The app config overrides them under `action`, for example `{name: truncated, truncate: 2}` or `{name: flow, batch: 4, drift: 1.0, seed: 42}`. `make_action` discovers the class from the module filename and supplies only its constructor arguments.
- `flow` trains the existing closure through one-step residual losses at clean/noisy mixed states.

Forward values of fixed and random truncation match full BPTT; only gradient connectivity differs. Their purpose is fresher, shorter backpropagation paths, not a different rollout metric.

## Flow objective

For each training invocation, compute one closed rollout from the same initial state under `torch.no_grad()`. Select transition indices without replacement, capped by `batch`, and expand them across the batch dimension before invoking the residual adapter. For clean state `q_n` and detached rollout state `r_n` at the **same trajectory time**, sample `alpha ~ Uniform[0,1]` per selected transition and form

```text
q_mixed = q_n + drift * alpha * (r_n - q_n)
v_target = (q_{n+1} - q_n) / tau
v = residual(q_mixed) / tau
loss = MSE(v, v_target)
```

`tau` is the solver transition `dt`, not `dt / eval_steps`. Clean target indices never change when mixing input states. In particular, this is not interpolation between `q_n` and `q_{n+1}` and not a probability path between adjacent DNS times. `drift=0` gives clean teacher forcing; `drift=1` uses the full detached displacement.

The QG residual is `q_closed_step(q) - q_base_step(q)`, with a detached base transition. Integrators are reset before independent teacher-forced transitions because multistep caches must not treat unrelated states as consecutive history. The objective captures the closure's first-step residual response; it is not an exact multistep-history objective.

The noisy rollout still has forward cost. Flow removes its backward graph and replaces a full differentiable rollout with one batched residual evaluation; it does not eliminate solver forward work.

## Training and testing metrics

The tokenizer calls `_eval.loss(self.forward)` for the selected action's training objective. All actions return scalar training loss: BPTT variants use sequence MSE and flow uses residual MSE.

`_eval(...)` always returns the full sampled rollout. `_eval.metric(_eval(...), _eval.target)` computes standard sequence MSE against the clean target. Consequently the tokenizer's `loss_hard` and `loss_relmse` remain comparable across actions. The tokenizer computes this hard evaluation every 100 iterations and at the final iteration, and plotting uses the resulting trajectories without action-specific branches.

## Deferred actions

`Adjoint` and `SMT` are explicit importable stubs. Adjoint requires a true discrete reverse recurrence using the solver transition and its state/cache semantics; detaching a rollout prefix is truncated BPTT, not adjoint. Its usual motivation is memory rather than the present speed/staleness goal.

SMT requires supervised memory states and a learned time-parallel encoder. A time-conditioned latent flow is intentionally not substituted for it. Deep-equilibrium actions are also deferred until a meaningful solver fixed point and implicit-gradient contract are defined.

## Extension boundary

New generic methods belong in separate files under `src/search/action/` and should reuse `Action.rollout`, `sample`, and `mse`. Solver-specific adapters belong under `src/apps/<solver>/action.py`. Keep the shared trainer small and keep detailed rationale in documentation rather than source comments.
