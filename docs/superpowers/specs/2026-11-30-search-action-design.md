# Design: Black-Box Solver Actions

## Goal

Support temporal sequence loss and interchangeable action-based training strategies without coupling generic rollout algorithms to QG internals. Optimize closure information from clean or drifting states instead of requiring every training iteration to backpropagate through a full, stale rollout.

Here, **action** refers to least action: solver trajectories are constructed from reusable transitions, not fixed inside a training method.

## Boundaries

`search/action/` is solver-agnostic. It knows tensors, black-box `step(state) -> state` callables, and metrics. It does not import QG, construct spectral states, reset QG integrators, or install closures.

`apps/qg/action.py` is the QG adapter. It uses `_state` and `QG.step` directly, converts physical vorticity to and from solver state, and returns tensors shaped `(batch, time, channel, height, width)`. QG-specific reset and cache policy belongs here.

`apps/qg_apost_bkm/_eval.py` owns solver construction, closure installation, fixed data, action selection, and plotting. The shared trainer continues to call `_eval(...)`, `_eval.metric(...)`, `_eval.target`, and `_eval.plot(...)` unchanged.

## Temporal Contract

A trajectory of `eval_steps` transitions contains `eval_steps + 1` frames, including its initial state. `eval_rate` selects frames `0::eval_rate` on the time axis; `eval_rate=1` includes every frame. `eval_steps` and `eval_rate` must be positive integers.

The target and the closed BPTT rollout start from the same clean state. `F.mse_loss` averages all sampled batch, time, channel, and spatial entries. Rollout plotting continues to show the final frame only; one-step flow-training plots use their aligned transition pair.

This fixes a present API mismatch: `QG.nn_step` returns only its final frame. The adapter calls `QG.step` directly instead of assuming `nn_step` produces a sequence. No changes to the QG repository are required.

## Generic Action API

An action is constructed with a black-box transition adapter, `steps`, and `rate`. `Action.rollout(initial, n_steps)` repeatedly invokes that adapter and stacks its outputs, including the initial frame. `Action.sample(trajectory)` applies `0::rate` on the time axis. `Action.metric` is ordinary MSE unless a method overrides it.

`__call__(initial, target)` returns the prediction. `target` exposes the prediction's aligned supervision. The evaluator sets `_eval.target = action.target` immediately after each invocation, so the existing trainer receives correctly aligned pairs without any method-specific branch. The QG adapter owns stepping, integrator resets, and full-horizon inference; it is not an argument to generic actions.

`BPTT` differentiates every solver transition, returns the sampled full trajectory, and uses the aligned clean trajectory for sequence MSE. This remains the default action.

`TruncatedBPTT` advances a configurable prefix without gradients, then differentiates the remainder. Its `truncate` parameter is the number of retained final transitions: `1` reproduces the last-step commented method, `2` the two-step method, and `steps-1` the early-detach method. A `RandomTruncatedBPTT` variant samples that retained length from the valid range. Forward values match BPTT; only gradient connectivity differs. Sequence MSE remains available, but states inside the detached prefix do not contribute temporal gradients.

## Flow Matching

Flow mode trains the existing closure's residual correction, not a new latent dynamics model. Clean DNS transitions provide `(q_n, q_{n+1})`. With `tau = dt / steps`, the target increment is `d = q_{n+1} - q_n`.

Sample transition indices without replacement, capped by a configurable `batch` count. All selected transitions form one minibatch, avoiding a Python loop over states. Before selection, compute the closed solver's full rollout from the same initial state without gradients. Select the noisy state `r_n` at the **same trajectory time** as the clean state `q_n`. Sample `alpha ~ Uniform[0,1]` and construct:

`q_alpha = (1 - alpha) q_n + alpha r_n`

Never interpolate between `q_n` and `q_{n+1}`: the two endpoints of the mixture are states at one trajectory time. `alpha=0` gives clean teacher forcing, while nonzero values expose the closure to states displaced by its own no-gradient rollout. A `drift` parameter scales the noisy displacement, with `drift=0` selecting clean states and `drift=1` the full noisy trajectory. The noisy rollout is detached, so no autograd graph is retained for it.

The clean DNS transition always supplies the supervision target. Mixing perturbs the input state, not the target time and not the target endpoint. The target remains `d = q_{n+1} - q_n`; there is no target velocity derived from the noisy rollout.

The adapter exposes `residual(q)`: it resets the closed integrator, applies the closure at `q`, converts that physical correction to spectral form, dealiases it, and runs the base QG explicit source through a fresh AB/Euler history. The returned physical residual is the differentiable Euler increment `(q_closed - q_base)`. This is closure supervision, not total-solver-velocity supervision. The base explicit source is evaluated without gradients; only the closure correction requires gradients. No implicit operator is needed for this action.

The flow loss is `MSE(v, d/tau)`, where `v` is the residual from the same-time mixed state. Teacher forcing requires an integrator reset before each transition, since the QG multistep cache must not consume unrelated states as consecutive history.

For the existing trainer contract, the evaluator returns a `Prediction` dataclass with `tensor` for visualization and `loss` for optimization. `Prediction.detach()` returns its detached tensor. `Evaluator.metric(prediction, target)` returns `prediction.loss` when present, otherwise MSE; `Evaluator.plot` uses `prediction.tensor` when present. Logging uses the flow objective as `loss_target`; it does not relabel that objective as one-step state MSE. The real prediction is the residual computed at the mixed state; `tensor` is a one-step inference trajectory for visualization, not a disguised loss carrier tensor. No tensor subclass or hidden tensor attribute is used.

`Prediction` belongs in the evaluator adapter layer, not in generic actions. Flow actions return a prediction/loss pair to the evaluator; BPTT actions return trajectories. The evaluator wraps flow output for trainer compatibility and always unwraps it at the plotting and metric boundaries.

For hard evaluation, the evaluator uses full BPTT trajectory inference and sequence MSE rather than treating the flow training pair as a full-horizon metric. This keeps hard evaluation comparable across action choices. Flow training displays its aligned one-step pair in the existing two-dimensional plotting panels; BPTT displays the final frame of its full rollout.

The initial implementation does not train a time-conditioned latent vector field. It is a clean-target residual objective on clean/noisy mixed states, not a probability-path flow objective between two successive DNS times.

## Deferred Methods

`Adjoint` and `SMT` are separate importable modules with explicit `NotImplementedError` behavior. They are interfaces and documentation anchors, not working substitutes.

Adjoint work must implement a true discrete reverse recurrence using the solver transition and its state/cache semantics. Detaching a rollout prefix is truncated BPTT, not adjoint. Its original motivation was memory, whereas the present goal is faster training from fresher states.

SMT needs a supervised memory representation and a learned time-parallel encoder. A time-conditioned latent flow is intentionally excluded from this version because it substantially overlaps that design space. Deep-equilibrium fixed-point actions are also deferred until a meaningful solver fixed point and an implicit-gradient contract are defined.

## Files

```text
src/search/action/
    __init__.py
    base.py
    bptt.py
    truncated.py
    random_truncated.py
    flow.py
    adjoint.py
    smt.py
src/apps/qg/
    __init__.py
    action.py
src/apps/qg_apost_bkm/_eval.py
src/apps/qg_apost_bkm/config.yaml
docs/search/action.md
tests/search/test_action.py
```

The existing user-added `eval_rate: 1` configuration remains unchanged. `action: bptt` selects the default explicitly. Flow options are `flow_batch`, `flow_drift`, and `seed`; `flow_drift=1` is the default, with a fresh `alpha` sampled per selected transition.

## Alternatives

Pure one-step drift matching minimizes no-gradient rollout cost but loses clean-state supervision and can reinforce the current model's errors. Interpolating between adjacent clean times confuses temporal transport with state corruption. The selected same-time clean/noisy interpolation perturbs only the input state while retaining the clean transition target. Computing the noisy trajectory once per training iteration costs a no-gradient full rollout, but avoids its backward graph and uses short, current-state closure supervision.

Checkpointed discrete adjoint preserves full-horizon gradients at lower memory cost but does not address the primary speed/staleness concern. A standalone latent flow would be a different model rather than a drop-in closure action.

## Verification

Use small scalar/vector black-box solvers to test exact trajectories, initial-frame inclusion, subsampling, MSE values, full and truncated gradient connectivity, random truncation bounds, and clean/drifting flow targets. Verify that deferred methods fail explicitly.

Run QG smoke tests with the project's runtime to compare the adapter's one-step and multi-step outputs with `QG.nn_step`, validate closure gradients, and exercise the evaluator's plotting and training interfaces. Preserve unrelated spatial plotting edits.
