# Channel-width refactor (`chan`)

## Goal

Turn the stack machine from a **single-channel** program (each op writes one
number/field per spatial cell) into a **standard neural network** with a
hidden width `chan`:

- `chan == 1`  -> exactly today's behaviour (a linear combination of terms)
- `chan > 1`   -> each op mixes its terms through a **matrix** instead of a
  linear combination, producing `chan` output channels

Everything else (reporting, plotting, the diagram, the evaluator) must handle
`chan > 1` **without a single `if` on the channel count**.  `chan` comes from
config; `qg_apriori_wide` is the test case (`chan: 2`).

A second, related goal: the mux weight matrix becomes a **real tensor** that
is saved as a checkpoint and plotted, and it must be able to be **2D**
(spatial: weights that depend on `xy`), which is the follow-on task.

---

## Where the "linear combination of terms" lives today

`OpStack.forward` (`src/space/operator.py`):

```python
working_set = torch.stack(items, dim=-1)   # (B, C, H, W, n_terms)
memory      = torch.stack([...], dim=-1)    # (depth, B, C, H, W, n_terms)
working_set = self._STE_select(p, hp, working_set, hardness)
```

`_STE_select` does `torch.sum(p * out, dim=-1)` — i.e. the mux's `p`
(a vector of length `n_terms`) is contracted against the last axis.  That
contraction is *the* linear combination of terms.

Today `C` (the channel axis of the stack) is always 1: `grid[1]` is `1` in
every config, and `self.register_buffer('stack', torch.ones((capacity, *grid)))`
makes the stack `(capacity, B, C=1, H, W)`.

**So `chan` is a new axis that has to be inserted between the batch axis and
the spatial axes** — the stack becomes `(capacity, B, chan, H, W)` and the
working set becomes `(B, chan, H, W, n_terms)`.

`grid` is currently `[B, C, H, W]` (or `[B, W]` for the 1D equation apps) and
`Vocab.shape = kwargs['grid']`.  The `C` slot in `grid` is *already* the
channel slot — currently unused (always 1).  This is the natural home for
`chan`.

---

## Shape convention (the single source of truth)

```
stack        (capacity, B, C, *spatial)
working set  (B, C, *spatial, n_terms)
mux weights  (n_terms, C_out, *spatial)     <- NEW: a matrix for chan > 1
```

Everything else in the codebase already uses "first axis = channel, rest =
spatial" for report payloads (`report.py` docstring, lines 24-36).  The mux
weight tensor is the one thing that has to grow a second axis.

---

## Design: the mux as a matrix

### Today's muxes

| class | parameter | role |
|---|---|---|
| `SoftmaxMux` | `term_logits (n)` | softmax over terms -> linear combination |
| `SigmoidMux` | `term_logits (n)` | sigmoid over terms -> linear combination |
| `TernaryMuxV4` | `weights (n)` | signed weight per term -> linear combination |
| `TernaryMuxV4Spatial` | `weights (n, *spatial)` | signed weight per term per cell |
| `TernaryMuxV3` | `term_logits (n)`, `weights (n)` | quantised signed weight |

### The refactor

A mux gets a **weight matrix** instead of a weight vector:

```
W : (n_terms, C_out)          chan == 1, non-spatial
W : (n_terms, C_out, *spatial) chan > 1, spatial
```

and the op's value becomes

```
out[c] = sum_t  W[t, c] * term_t        (channel-wise linear map)
```

which for `C_out == 1` degenerates to exactly today's `sum_t p[t] * term_t`.

**Key insight for "no if statements":**  the `chan == 1` case is not a special
case — it is the *same* contraction with a matrix of shape `(n, 1)`.  The
mux always returns a matrix; the operator always does the same einsum.  The
only thing that changes with `chan` is the **shape** of `W` and how the
**report** renders it.

So:

```python
# operator.py
working_set  # (B, C_in, *spatial, n_terms)
p            # (n_terms, C_out, *spatial)  -- the mux's matrix
out          # einsum over the term axis
```

For the spatial case, `p` is `(n_terms, C_out, *spatial)` and
`working_set` is `(B, C_in, *spatial, n_terms)`.  We want

```
out[b, c_out, s] = sum_t  W[t, c_out, s] * term[b, :, s, t]
```

Note `*spatial` appears in *both* W and the term field, so the contraction is
over `t` and `C_in` but **not** over `s` — except that `C_in != C_out` in
general, so the term has to be reshaped.

Two different contraction plans:

**(a) `C_in == C_out`** (the recurrent case — an op reads what the previous op
wrote): `W[t, c]` contracts with `term[..., c, t]` -> `out[..., c]`.

**(b) `C_in != C_out`** (the token case — an op reads the *fixed* inputs
`q`, `psi`, `u`, `v` which have `C_in = 1`): `W[t, c]` contracts with
`term[..., t]` broadcast over `c`.

This is the crux and needs a decision from the user — see **Question 2**.

---

## Files to change

| file | change |
|---|---|
| `src/space/param/mux.py` | mux weights become `(n, chan, *spatial)` matrices; add a matrix-mux class |
| `src/space/param/mux.py` | `_spatial_shape` already assumes `(B,C,H,W)` — keep |
| `src/space/operator.py` | contraction becomes a matrix multiply; no `chan` branch |
| `src/space/operator.py` | `OpStack.read` / `stack` / `working_set` reshape for the new axis |
| `src/space/tokenizer.py` | `Stack.__init__`: stack buffer gets `chan`; `capacity` interacting with `chan` |
| `src/space/tokenizer.py` | `Stack.forward`: `stack[-1]` is `(B, chan, *spatial)`; the output must be reduced to `(B, 1, *spatial)` for the evaluator |
| `src/space/report.py` | `MuxReport.weights` becomes `(K, chan, *spatial)`; `select_channels` must select over the *term* axis |
| `src/space/report.py` | `render_mux` / `render_gate` / `Diagram.from_reports` render a matrix, not a vector |
| `src/space/report.py` | `plot_op` / `plot_stack` plot the matrix (heatmap per (term, out-channel) pair) |
| `src/space/param/gate.py` | gate becomes per-channel: `GateReport.values` `(G, chan, *spatial)` |
| `src/space/param/affine.py` | affine scale/shift become per-channel tensors |
| `src/space/param/mag.py` | `mag` / `mag_field` already reduce over the channel axis — check |
| `src/space/diagram.py` | `OpNode.channels` becomes `(name, out_channel, mean, std)` |
| `src/space/tokenizer.py` | the weight print statement -> a tensor dump (checkpoint + plot) |
| `src/search/run_search.py` | pass `chan` through; save the weight tensor artifact |
| `src/utils/run_manager.py` | `save_artifact` must handle a raw `torch.Tensor` -> `.pt` |
| `src/apps/qg_apriori_wide/config.yaml` | already has `chan: 2` |
| `src/apps/*/_eval.py` | the evaluator must accept a `chan`-wide output and reduce it |

---

## The output reduction (the "no if statements" crux)

The evaluator's `metric(y_hat, target)` compares against `target` of shape
`(B, 1, H, W)`.  With `chan > 1` the stack's top is `(B, chan, H, W)`.

Two candidate reductions:

1. **Fixed init column**: the stack buffer is initialised so that channel 0
   holds the input and channels 1..chan-1 start at zero; the *output* is
   always channel 0.  The other `chan-1` channels are hidden state that the
   program can use as scratch space but never has to explain.  This is
   exactly "hidden width = chan" and matches the user's phrasing.
2. **Learned read-out**: a final learned linear map `(chan -> 1)`.

Option 1 requires *no* new machinery: the stack buffer is
`(capacity, B, chan, *spatial)`, channel 0 initialised to 1 (the constant
"identity" input), channels 1.. to 0, and `forward` returns `stack[-1][:, :1]`.
The reduction is a **slice**, not a branch — same code for `chan == 1`.

Option 2 adds a parameter and a stage, and changes the meaning of "the
program".

**Question 3** asks the user to choose.

---

## The weight tensor: checkpoint + plot

Today the "print statement that shows the current weights" is
`self.detokenize()` -> `Diagram` -> the terminal table, where each op's
channels are summarised as `(name, mean, std)`.

With `chan > 1` the weight is a matrix `(n_terms, chan, *spatial)`.  The
plan:

- **Checkpoint**: `run_manager.save_artifact("weights", tensor)` — needs
  `save_artifact` to accept a raw `torch.Tensor` (currently it falls through
  to the pickle fallback, since a Tensor has no `state_dict` and no `savefig`).
  Add `isinstance(obj, torch.Tensor) -> .pt` **before** the `dict` branch.
- **Plot**: a new figure per op (or one figure for the whole stack) showing
  the weight matrix as a heatmap: x = out-channel, y = term, colour = weight.
  For the spatial case, one heatmap per (term, out-channel) pair — the same
  "small multiples" pattern `plot_stack` already uses.

`plot_stack` currently draws a **bar per channel** for a 1D mux and a
**heatmap per channel** for a spatial mux.  With a matrix it becomes a
**heatmap of the matrix** (terms x out-channels) — and the "is_spatial"
branch disappears naturally: a `(n, chan)` matrix is *always* 2D, so it is
*always* a heatmap.  That is the "no if statements" win: **make the
1-channel case a 1-column matrix and the bar chart disappears entirely.**

Wait — that changes the `chan == 1` look drastically (a 1-column heatmap
instead of a bar chart).  That might be fine, or the bar chart might be
preferred for `chan == 1`.  **Question 4.**

---

## 2D (spatial) weights

`TernaryMuxV4Spatial` already exists and already produces `(n, *spatial)`
fields.  It needs to become `(n_terms, chan, *spatial)` for the matrix case.

The user says: *"we need to allow for 2D weights (weights that depend on xy,
currently they do not; see spatial); as soon as this works, that will be the
next task. Though likely 2D weights will be sparse, or at the end (mixture of
channels); as feature maps, since we don't just want to encode all the
information into the feature maps but rather the features themselves."*

Reading: the 2D weight is *not* the first thing to build — it's the **next
task**, but the refactor must **not preclude** it.  The requirement on this
refactor is that the weight tensor's shape has room for a trailing spatial
axis, and that the reporting/plotting path already handles it (`report.py`'s
docstring already claims it does).

So the shape `(n_terms, chan, *spatial)` is chosen now, and `TernaryMuxV4Spatial`
becomes `(n_terms, chan, *spatial)`.  Whether the *spatial* mux is actually
*used* in `qg_apriori_wide` is a config choice — **Question 5**.

---

## Locked-in design (decided with the user)

| Decision | Choice |
|---|---|
| Mux form | **All muxes become matrices** — `logits/weights (n_terms, chan)`; softmax over `dim=0` per column |
| Contraction | **One matrix** `W:(n_terms, chan, chan)`; fixed inputs broadcast (tiled) `1 -> chan` |
| Read-out | **A mux** with `n=chan`, weights `(chan, 1)`, mux type selectable from config |
| Plot | **Always a matrix heatmap** (terms x out-channels); no bar-chart branch |

Notes from the user:

- "Technically this is not true, but we have a stack, so `c_in == c_out` except
  for the very first layer, and all activations that use past steps and
  current steps are special pointwise anyways for now (+, *)... otherwise the
  state is just N,C,HW.. anyways."
- "Broadcasting will make everything easier, but from the output/interpretation
  point of view it's more confusing (maybe we separate for the report? we can
  come back to this)."  -> The report keeps the **term axis** intact, so a
  report consumer can tell the terms apart by *which token* they are; the
  channel structure is uniform.

### The resulting shapes

```
stack         (capacity, B, chan, *spatial)
working set   (B, chan, *spatial, n_terms)
memory        (arity,  B, chan, *spatial, n_terms)
mux matrix W  (n_terms, chan, chan)        # non-spatial mux
mux matrix W  (n_terms, chan, chan, *spatial)  # spatial mux
```

The contraction is one einsum in both cases:

```
out[b, c, s] = sum_t sum_k  W[t, c, k] * term[b, k, s, t]
```

For `chan == 1` this is exactly today's `sum_t p[t] * term[..., t]` — the
`chan == 1` case is the *same* code with a `(n, 1, 1)` matrix.

### Strategy: the matrix always has an in-channel axis

Every mux keeps a `(n_terms, chan_in, chan_out)`-shaped weight; `chan_in` is
`chan` for everything derived from the stack, and the fixed inputs are
**tiled** from 1 to `chan` so `chan_in == chan` always.  This is what removes
the "`C_in != C_out`" special case entirely: there is only one contraction.

### The read-out is a mux

The readout is a mux with `n = chan` and `chan_out = 1`:

```
readout_weights : (chan, 1)          # -> (chan, 1, *spatial) later
out = einsum('tcs,tc->s', readout_w, stack)
```

Its **type** is selectable from config (`readout: ternary | softmax |
sigmoid | spatial`), the same way `param v0..v3` are, so it can later become
spatially varying (feature learning).

---

## Non-goals for this refactor

- The MCTS search (`src/search/MCTS.py`) — **already broken** (imports
  `Scalar` from `space.tokenizer`, which does not exist).  Out of scope; it
  stays broken.
- `wandb` logging (the `Buffer` imports it but nothing uses `Buffer`).
- Making the spatial mux *sparse* / feature-map-like — that is the stated
  follow-on task.

---

## What was actually built

The implementation follows the locked-in design above.  Four things came out
differently from the plan, each for a concrete reason.

### 1. The matrix is `(n_terms, chan_in, chan_out)`, and there is one contraction

The plan's "Strategy" section above describes this, and it held up: every mux
returns a `(n_terms, chan, chan)` matrix (plus the spatial axes for a spatial
mux), the fixed inputs are tiled `1 -> chan`, and the op always contracts:

```
out[b, c_out, s] = sum_t sum_k  W[t, k, c_out] * term[b, k, s, t]
```

`chan == 1` is the `(n, 1, 1)` specialisation of that same einsum — no branch
anywhere.

### 2. The read-out is `(chan, chan, 1)`, not `(chan, 1)`

A read-out with shape `(chan, 1)` has no in-channel axis, so it could not be
mixed by the *same* contraction as the ops.  Giving it the full
`(chan, chan, 1)` shape makes it a mux like any other: the term axis is the
stack's channels, the in-channel axis is the stack's channels, and the
contraction is the one einsum, reused verbatim.

```python
out = einsum('tko,btkS->boS', readout_w, stack)
```

### 3. The stack's channel lift

The stack buffer is `(capacity, B, chan, *spatial)`, but an *incoming* value
(the evaluator's field) can have a single channel.  `Stack._lift_channels`
repeats it up to the hidden width, the same way a term with one channel is
tiled before the mux contracts it.

### 4. Two things the old code did that had to change

**`einsum` does not type-promote; `*` does.**  The old contraction was
`torch.sum(p * out, dim=-1)`, and `*` silently promotes float32 to float64 —
which is how the machine survived the qg evaluator working in float64.  The
new contraction is an einsum, which insists on matching dtypes.  `OpStack._align`
casts the matrix to the terms' dtype, restoring the old behaviour.

**The stack-slot mix was dead code.**  The op mixed the stack's memory
through the mux and then immediately overwrote the result with a raw read of
the stack (`memory = self.read(stack, 1)`), so the memory mix never reached
the stack.  Carrying it over into the refactor would have meant maintaining a
second contraction whose result is thrown away — so it was removed, and the
memory read in `process_stack` with it.  What is left is one mixing
contraction, used once.

The result: the op's value is the matrix contraction of its terms, and the
stack keeps its slots.

### What this means for the learned matrices

With a vocabulary of **pointwise** tokens (`q`, `psi`, `+`, the derivatives),
the gradient of `W[t, k, o]` is `term[k] * g_o` — the same for every `k`,
because every channel of a pointwise term carries the same field.  So the
matrix stays rank-1 and every `(term, channel-pair)` row of the terminal
table shows the same number.  That is a property of the *vocabulary*, not of
the mechanism: the read-out's own matrix does differentiate across its
output channel, and a token that mixes channels (one that combines two
channels) differentiates the op's matrix as well.

### The shapes, as built

```
stack          (capacity, B, chan, *spatial)
working set    (B, chan, *spatial, n_terms)
mux matrix W   (n_terms, chan, chan)             # non-spatial mux
mux matrix W   (n_terms, chan, chan, *spatial)   # spatial mux
readout W      (chan, chan, 1)
```

### The artifacts

`Stack.weight_tensors()` returns one matrix per op plus the read-out's, and
`run_search.py` saves each as its own `.pt` artifact:

```
artifacts/weights_op0.pt ... weights_opN.pt, weights_readout.pt
```

### 5. The mux type was never actually selectable

The plan assumed the op's mux type could be picked from config.  It could not:
`Vocab.__init__` hardcoded `operator_bases = [OpRep, OpParam]` (so `OpParamV3`),
and `run_search.py`'s `_Operator=Operator(bases)` kwarg was swallowed by
`**kwargs` and ignored.  The spatial mux (`TernaryMuxV4Spatial`) was therefore
unreachable in the running program — confirmed pre-existing at `HEAD` via
`git show HEAD:src/space/tokenizer.py`.

`Vocab.__init__` now honours either the bases or a pre-built `_Operator`, and
`space/tokenizer.py` carries the registry:

```python
_PARAMS = {"v0": OpParamV0, "v1": OpParamV1, "v2": OpParamV2,
           "v3": OpParamV3, "v4": OpParamV4}

def operator_bases(kind="v3"):
    param = _PARAMS.get(str(kind).lower(), OpParamV3)
    return [OpRep, param]
```

so the config carries the choice the same way it carries the read-out's:

```yaml
chan: 2
param: v4        # v4 = ternary over space; absent -> v3
```

### 6. A bug in the diagram's spatial summary

`diagram.py` reduced the mux matrix with `w.mean(dim=2)`, but after the
reshape the tensor is `(K, n_pairs, *spatial)` — so `dim=2` was the first
*spatial* axis, not the channel axis.  Each `means[row][pair]` was therefore a
list, not a float, and `max(..., key=lambda i: max(abs(v) for v in means[i]))`
died with `TypeError: bad operand type for abs(): 'list'`.  Reduced over all
the spatial axes instead:

```python
spatial_axes = tuple(range(2, w.dim()))
means = w.mean(dim=spatial_axes).cpu().tolist()
stds  = w.std(dim=spatial_axes, unbiased=False).cpu().tolist()
```

### 7. What was verified

**The 2D (spatial) weight path works end to end.**  With `param: v4`:

```
op0 mux weight matrix: (5, 2, 2, 64, 64)
readout matrix:        (2, 2, 1)
forward out:           (1, 1, 64, 64)
op0 final weights:     (5, 2, 2, 64, 64)   is_spatial: True
op0 grad:              (5, 2, 2, 64, 64)   nonzero: True
readout grad:                          nonzero: True
```

The plot renders as a heatmap grid (terms x channel-pairs) with the
`0-0 / 0-1 / 1-0 / 1-1` tick labels, and the terminal diagram shows one row
per channel pair (`ω[0->0]`, `ω[0->1]`, `ω[1->0]`, `ω[1->1]`), with the
spatial entries summarised as `mean ± std`.

**The config key reaches the mux.**  Driven through `run_search.py`'s own path
(`operator_bases(cfg.get("param", "v3"))` -> `build_vocab(_Operator=...)` ->
`Stack`), `param` absent gives the `(5, 2, 2)` matrix and `param: v4` gives
the `(5, 2, 2, 64, 64)` one.

**`qg_apriori_wide` (the test case) reaches the same result as before the
refactor**: `loss_target: 2.76e-07`, `loss_relmse: 4.32e-04`, program
`+ δy∂y δₓ∂ₓ ψ + δₓ∂ₓ ψ`, 21 iterations; all eight artifacts written and
correctly shaped — `weights_op0..6.pt` `(5, 2, 2)` and `weights_readout.pt`
`(2, 2, 1)`.

**The single-channel path still works** (`qg_apriori_deep`, `chan` absent so
`chan == 1`): `loss_target: 7.05e-08`, `loss_relmse: 1.10e-04`, against the
pre-refactor baseline's `2.80e-07` / `4.38e-04`.  The refactor converges
*better* here, and the artifacts are the `(5, 1, 1)` specialisation — so
`chan == 1` really is the same code path, not a branch.

---

## The mux cleanup

A follow-up pass over the same code, tightening the mux family.

### 8. One weight matrix per mux, named `weights`

Every mux now keeps exactly **one** parameter, named `weights`:

| mux | parameter | note |
|---|---|---|
| `TernaryMuxV4` | `weights` | the signed coefficients |
| `TernaryMuxV4Spatial` | `weights` | the same, over space |
| `ReadoutMux` | `weights` | the read-out's own matrix |

The muxes that carried a *second* matrix — `SoftmaxMux` and `SigmoidMux`
(a logit matrix whose softmax/sigmoid was the weight) and `TernaryMuxV3`
(a continuous `weights` plus a `term_logits` that drove a straight-through
keep-probability) — are **parked in `space/param/mux_old.py`** together with
the `OpParamV0/V1/V2` classes that wrapped them.  The config's `param:` key
now selects `v3` (ternary) or `v4` (spatial) only.  The parked muxes still
work; they are simply not reachable from the config.

The rule they leave behind: **if a probability is wanted again, it is
derived from `self.weights`**, not kept as a second matrix.

### 9. The read-out is special

The read-out has no working set, no temperature and no entropy, so it does
not pretend to have one.  It carries its matrix `(chan, chan, 1)` and
contracts it against the stack directly:

```python
mixed = torch.einsum(f"tko,{L}k{S}->{L}o{S}", w, stack_in)
```

Gone: the `p()` round trip, the `n`/`chan`/`grid` fallbacks, the hand-built
weight shape.  `SpatialReadoutMux` is the spatial variant — the matrix
becomes `(chan, chan, 1, *spatial)` and its report carries the field.

### 10. No `movedim`: the format was already consistent

The working set is `(B, chan, *spatial, n_terms)` — **NBCHW with the term
axis trailing** — and so is everything else (the stack is
`(capacity, B, chan, H, W)`, the terms are `(B, chan, H, W)`).  The
`movedim` in `_mix` was gratuitous: einsum names axes wherever they lie.

```
old:  terms.movedim(-1, 2)   ->  "tko,bktS->bkoS"
new:  no move                ->  "tko,bkSt->bkoS"
```

`_to_term_major` and the `chan_axis` machinery are gone; `mag.py` needed no
change (it already assumed the term axis was last).

Verified **bit-identical** on the real tensors across all three live
configurations (wide/chan=2, wide-spatial/chan=2, deep/chan=1):
max abs difference `0.000e+00`, `torch.equal` true.

### 11. The einsum label discipline

`einsum` has only 26 letters and a *repeated* subscript means a diagonal
contraction, so every axis needs its own letter.  The batch axis used to be
hardcoded as `b` while `einsum_labels` handed out `a, b, c, ...` for the
spatial axes — a collision waiting to happen (`RuntimeError: einsum():
output subscript b appears more than once in the output`).  Every axis now
gets its letter from `einsum_labels`, including the batch:

```python
L = einsum_labels(1, taken="tkoc")      # the batch axis
S = einsum_labels(nsp, taken="tkoc" + L)
mixed = torch.einsum(f"tko,{L}k{S}->{L}o{S}", w, stack_in)
```

### 12. What the cleanup preserved

`qg_apriori_wide` after the cleanup: `loss_target: 2.76e-07`,
`loss_relmse: 4.32e-04`, program `+ δy∂y δₓ∂ₓ ψ + δₓ∂ₓ ψ` — **identical to
before it**, and all eight artifacts written with the right shapes.

The full check covers five configurations (wide/v3, wide/v4, deep/v3, the
spatial read-out, and the parked muxes), each with the forward, the report,
the plot, the diagram, the saved weight tensors and a gradient check.

---

## The collected weights

The last request: the weight matrices go into **one** file, and there is a
heatmap of them.

### 13. One file, two tensors

The per-layer loop in `run_search.py` wrote one `.pt` per op plus one for
the read-out — eight files for seven layers.  `Stack.weight_stack()` now
collects them into a dict of two tensors:

```python
ops = [op.weight_tensor().cpu() for op in self.ops]
return {
    "ops": torch.stack(ops) if ops else torch.zeros(0),
    "readout": self.readout.weight_tensor().cpu(),
}
```

```
ops      (n_ops, n_terms, chan, chan)             # + spatial axes for v4
readout  (chan, chan, 1)
```

The ops all share the mux's shape, so they stack with **no padding** — the
stack is homogeneous by construction, not by a special case.

The read-out stays separate for a reason: it is not one of the layers.  Its
*terms* are the stack's channels rather than the vocabulary's terms, and it
flattens everything into one output channel.  Flattening it into the layer
stack would lose exactly that distinction.

`RunManager.save_artifact` gained a branch for a dict of tensors (placed
before the YAML fallback, which would otherwise have tried to serialise
tensors as YAML):

```python
elif isinstance(obj, dict) and obj and all(torch.is_tensor(v) for v in obj.values()):
    filepath = artifacts_dir / f"{filename}.pt"
    torch.save({k: v.detach().cpu() for k, v in obj.items()}, filepath)
```

### 14. The weight plots

The plotting code lives in its own package, `src/space/plot/`, with **one job
per module**:

| module | job |
|---|---|
| `data.py` | what the plots read — the collector and the `WeightStack` it returns |
| `style.py` | how they look — the shared colour scale, the fonts, the `save` helper |
| `cells.py` | the drawing primitives — a matrix cell, a value cell, a boxed label |
| `matmul.py` | the stack as a chain of matrix multiplications |
| `flow.py` | the stack as a left-to-right pipeline, in depth |
| `projection.py` | the whole stack as one table |

`Stack.plot_weights(version=...)` is the wrapper, and `run_search.py` saves
the figures.

Every figure is written through `style.save`, which deliberately does **not**
pass `bbox_inches="tight"`: that re-crops each figure to whatever the
artists happen to occupy, so two runs with slightly different text come out
with slightly different spacing.  The figures lay themselves out instead, so
the spacing is the same every time.

**The collector** (`collect_weights`) gathers everything the plots need
into one object: the ops' matrices stacked as `(n_ops, n_terms, chan_in,
chan_out)`, the affine's per-op `scale` and `offset`, the read-out's own
matrix, and the vocabulary's names.  A spatial mux's extra axes are averaged
out (`ops_t.dim() > 4`), since one cell cannot show a field.

**The constant `1`** is not a vocabulary token — it is the affine's `offset`
(the value) weighted by the affine's `scale` (the weight), i.e. one more
term of every op's sum.  The collector carries the affine's scale and shift
for exactly this reason, and both plots draw the constant as the last row
of every block.

**Version 1 — `plot_weight_matmul`.**  The stack runs **right to left**
(op0 is the rightmost block, the last op the leftmost).  Each block is
flattened to look like a product:

```
 term names │ term values │  Σ  │ weights
 (rotated)  │ (one column │ sum │ (one chan_in x chan_out
             │  per chan)  │     │  matrix per term)
```

The term names are turned on their side in a narrow gutter, so the block
itself stays a picture.  Between the value layer and the weight layer is a
vertical strip with the summation arrow — that is where the terms are added
up.  Each term contributes one little `chan_in x chan_out` matrix of
weights, with every cell carrying its value.  The constant `1` gets its own
row below the vocabulary terms, with its offset written out and its scale
cells drawn like any other term's weights.

**Version 2 — `plot_weight_flow`.**  The stack runs **left to right** in
execution order (op0 first).  Each op is a slab drawn in depth: the terms
stack up behind the channel plane, faded the further back they sit, so the
figure reads as a pipeline rather than a table.  The same constant rides at
the bottom of every slab.

**Version 3 — `plot_weight_projection`.**  The whole stack as **one table**:
the vocabulary's terms run down the page, the stack's layers run across it,
and each cell is that pair's channel matrix drawn as a matrix (inputs
across, outputs down).  For `qg_apriori_wide` that is 5 rows × 7 columns of
2×2.  The constant `1` is a row of its own at the bottom, and — like the five
operators — it is **named in the left-hand gutter**, in the same box and at
the same size, so it reads as one more term of the sum.  It has no input
channel, so its row is a row of values rather than a matrix: each cell holds
the **affine's scale** for that layer and the **affine's shift** is written
out underneath, one number per channel.  The constant's weight and value are
per **layer** (each op carries its own affine), not per term, so its row
runs across the layers exactly like the term rows do.

All three share one colour bar (centred on zero, `TwoSlopeNorm`) so the cells
are comparable across the whole figure.  The first two draw the terms down
the page and the channels across it; the third projects the whole stack onto
one table.

The algebra behind the matmul drawing: an op computes
`out[o] = Σ_k Σ_t W[t,k,o] · term[t,k] + scale[o] · offset`, i.e. a plain
matrix product `Σ_{k,t} A[k,t] · B[k,t,o]` with `A = termᵀ` and `B = W`.  The
**term** axis is the contracted one; the in-channel axis survives.

### 15. What was verified

**The collector is exact.**  `weightstack_check.py` asserts
`torch.equal(ws["ops"][i], per_op[f"op{i}"])` for every op and the same for
the read-out, across wide/v3, wide/v4 and deep/v3.  The shapes come out as:

| config | `ops` | `readout` |
|---|---|---|
| wide, `param: v3` | `(7, 5, 2, 2)` | `(2, 2, 1)` |
| wide, `param: v4` | `(7, 5, 2, 2, 64, 64)` | `(2, 2, 1)` |
| deep (`chan` absent) | `(7, 5, 1, 1)` | `(1, 1, 1)` |
| wide, spatial read-out | `(7, 5, 2, 2)` | `(2, 2, 1, 64, 64)` |

Note the `chan == 1` case: the *same* collector produces `(7, 5, 1, 1)` — the
single-channel specialisation falls out of the matrix shape rather than
needing its own branch.

**Both plots render.**  From the trained `qg_apriori_wide` checkpoint the
matmul figure comes out at `(7, 5, 2, 2)` with the constant row present
(`labels: ['ω', 'ψ', 'δₓ∂ₓ', 'δy∂y', '+', '1']`), the op order reversed
(op6 leftmost, op0 rightmost) matching the title, the rotated labels in the
gutter, the summation strip joining the constant row, and one shared colour
bar.

Note on the trained run: with a *pointwise* vocabulary the gradient
`dL/dW[t,k,o]` is `term[k] * g_o` — the same for every `k` — so the learned
matrices stay exactly rank-1 and all four entries of a given (op, term)
agree.  That is a property of the vocabulary, not of the mixing mechanism:
the figure still draws the real `chan_in x chan_out` matrix rather than
collapsing it, because a spatial mux or a different vocabulary can break
the rank-1 shape.

**The end-to-end run writes both.**  `run_search.py` on `qg_apriori_wide`
produces `artifacts/weights.pt` (the two collected tensors) plus
`artifacts/weights_matmul.png`, `artifacts/weights_flow.png` and
`artifacts/weights_projection.png`, all registered in `manifest.json`.
The projection is the table view: the terms down the page, the layers across
it, one channel matrix per cell.

---

## Loose ends

- `Stack.weight_tensors()` (the per-layer dict) is no longer used by
  `run_search.py`.  It is the reference the collector is verified against, so
  it has stayed; it can go once the collector is trusted on its own.

