# Black-Box Solver Actions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement interchangeable BPTT, truncated BPTT, and same-time clean/noisy residual-flow training with QG-specific mechanics isolated from generic actions.

**Architecture:** Generic actions accept black-box `step` and `residual` callables. QG owns solver state, integrator resets, and transition scaling. Training uses the selected action's loss; testing always uses full-rollout sequence MSE, with flow plotting invoking the full rollout separately.

**Tech Stack:** Python 3.12, PyTorch 2.9, QG `_state`/`QG.step`, pytest, OmegaConf.

## Global Constraints

- `search/action` must not import QG or depend on solver internals.
- `eval_steps` and `eval_rate` are positive integers; trajectories include the initial frame.
- Clean/noisy mixing uses equal trajectory indices only, never adjacent clean times.
- Flow supervision is the clean transition increment divided by `tau=dt`.
- BPTT remains the default. The shared trainer is unchanged.
- Detailed design rationale belongs in `docs/search/action.md`, not long code comments.

### Task 1: Generic BPTT Actions

**Files:**
- Create: `src/search/action/{__init__,base,bptt,truncated,random_truncated,adjoint,smt}.py`
- Test: `tests/search/test_action.py`

**Interfaces:**
- Adapter: `step(q: Tensor) -> Tensor`.
- `Action(step, steps, rate, tau)`; `BPTT(initial, target) -> (sampled_trajectory, sampled_target)`.
- `TruncatedBPTT(..., truncate)` and `RandomTruncatedBPTT(...)` share the base rollout.

- [ ] Write failing tests for exact initial-inclusive rollout, `0::rate` MSE, and full/truncated gradients. Use `step(q) = q * weight` and assert that full BPTT propagates through all frames while a one-step truncation detaches earlier contributions.
- [ ] Run `PYTHONPATH=src .venv/bin/pytest tests/search/test_action.py -v` with the project Python path and confirm import failure before implementation.
- [ ] Implement `Action` with input validation, `rollout`, `sample`, and `mse`; implement BPTT and two truncation classes in separate files. Implement `Adjoint` and `SMT` constructors raising `NotImplementedError` with pointers to the design documentation.
- [ ] Run the same tests and verify exact expected gradients and shape `(batch, time, channel, height, width)`.
- [ ] Commit `Add generic black-box BPTT actions`.

### Task 2: Same-Time Clean/Noisy Residual Flow

**Files:**
- Create: `src/search/action/flow.py`
- Modify: `src/search/action/__init__.py`, `tests/search/test_action.py`

**Interfaces:**
- Flow adapter additionally provides `residual(q: Tensor) -> Tensor`.
- `FlowMatching(..., batch, drift, generator)` returns a scalar residual loss.
- The clean target always uses `target[n+1] - target[n]`; mixing never changes target indices.

- [ ] Write a failing deterministic test with clean frames `[0, 1, 3]`, noisy frames `[0, 10, 100]`, a fixed `alpha=0.25`, and a recording residual function. Assert inputs are `[0, 2.5]` at times `[0, 1]`, not mixtures of `[0, 1]` or `[1, 3]`. Assert the targets are `[1, 2] / tau` and that residual gradients reach the closure weight.
- [ ] Implement one detached full noisy rollout per invocation, sampled transition indices without replacement, per-transition `alpha`, and `mixed = clean + drift * alpha * (noisy-clean)`. Compute MSE between residual increments and clean increment/tau.
- [ ] Test `drift=0` yields clean states and `drift=1` uses the full noisy displacement. Test `batch` clamping and random-generator determinism.
- [ ] Run `tests/search/test_action.py` and commit `Add same-time residual flow action`.

### Task 3: QG Adapter and Evaluator Integration

**Files:**
- Create: `src/apps/qg/{__init__,action}.py`
- Modify: `src/apps/qg_apost_bkm/_eval.py`, `src/apps/qg_apost_bkm/config.yaml`
- Test: `tests/search/test_qg_action.py`

**Interfaces:**
- `QGAction(solver, base_solver, dt, reset)` implements `step`, `trajectory`, and `residual`.
- `QGAction.residual(q)` returns detached-base-subtracted closed physical increment.
- `Prediction` in `_eval.py` exposes only the scalar `loss`; `detach()` returns that detached loss.
- `_eval.metric` selects explicit flow loss or standard MSE; `_eval.plot` invokes the full rollout for flow.

- [ ] Write failing QG tests comparing adapter terminal frames to `QG.nn_step`, confirming a nonzero closure produces nonzero residual gradients, and checking a base-only closure gives zero residual.
- [ ] Move `_state`, spectral conversion, and rollout mechanics out of the BKM evaluator into `QGAction`. Preserve clean trajectory generation and terminal base plotting.
- [ ] Instantiate `BPTT` by default, `TruncatedBPTT`, `RandomTruncatedBPTT`, or `FlowMatching` from `action` config. On `_eval=True`, always use full BPTT inference and the full sampled clean target.
- [ ] For flow, expose only the true residual loss through `Prediction`. Testing always uses full-rollout sequence MSE, and plotting invokes full rollout separately.
- [ ] Run QG tests and a reduced-grid evaluator smoke test for default BPTT, one truncated setting, and flow. Verify finite scalar loss, nonzero closure gradients, and successful final-frame plot generation.
- [ ] Commit `Integrate QG actions and residual flow training`.

### Task 4: Documentation and Full Verification

**Files:**
- Create: `docs/search/action.md`
- Modify: `docs/superpowers/specs/2026-11-30-search-action-design.md` if implementation reveals a contract correction.
- Test: `tests/search/`

- [ ] Document configuration, action semantics, first-step residual approximation, same-time mixing, and deferred adjoint/SMT/DEQ scope. State that a no-grad noisy rollout still has forward cost.
- [ ] Run `PYTHONPATH=src /home/mitt-rpc/Desktop/ml/autoencoders/.venv/bin/python -m pytest tests/search -v` and the existing `tests/test_reproducibility.py`.
- [ ] Run `git diff --check`, verify the shared trainer and unrelated plot files are untouched, and inspect the final diff.
- [ ] Commit `Document black-box solver actions`; push only if permitted. Do not claim remote publication if permission is denied.
