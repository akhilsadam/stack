# Design: Stack Simplification (`space/sym`)

## Goal

Turn a trained stack's learned weights into a readable equation and a simplified
version of it. `space/sym` consumes the weight bundle the stack already produces
(`space/plot/data.py`) and returns `(equation, simplified)`. Three variants
share one base class and are selected from config, the way
`search/action/config.yaml` selects a solver action.

Here "sym" means symbolic: the representation is the stack weights, and the
operator names are known from the vocabulary. Symbols are derived, not stored.

## Boundaries

`space/sym` is solver-agnostic. It imports torch and sympy and reads a
`WeightStack`. It never imports QG, never touches a solver, and never runs the
solver: the stack's own forward pass is the only evaluator used.

`apps/<app>/_sym.py` is the app's rule set and symbols. It is a plain module,
imported by name from config, so an app supplies rules without `space/sym`
knowing its vocabulary.

`space/tokenizer.py` owns one new method, `simplify()`, that collects the stack's
weights, applies the configured sym variant, and returns the result. It is
called by the search loop at the end of training, and by nothing else for now.

## The equation

A stack of L ops reads

```text
x_l = a_{l,o} * ( sum_{i,t} W_{l,o,i,t} * T_{l,t}(x_{l-1,i}) ) + b_{l,o}
```

where `T_{l,t}` is dictionary token `t` applied to channel `i` of the stack,
`W` the op's matrix, `a`/`b` the affine's scale and shift, and the readout
`R_{o,i}` combines the top item's channels into the output.

The **flattened** expression is the composition of all L steps, with every
`T_{l,t}` written out. Because each op is itself linear in its channels, the
flattened form is a sum of terms of the shape

```text
coefficient * (nested operators applied to the input symbol)
```

so the whole stack becomes one sympy `Add` whose summands carry a coefficient
and an operator nest. This is the representation: the weights are the
coefficients, the nests are the labels.

Shrinking is then arithmetic on that `Add`:

- **equivalency rules** merge nests that denote the same operator
  (`Lap∘InvLap -> Id`), so terms that only differed by an equivalent nest
  collect together;
- **coefficient cancellation** drops summands whose coefficient is below a
  threshold, which is what removes an op that learned to do nothing;
- **basis reduction** regroups the surviving summands over the dictionary
  basis, so what remains is expressed in the app's own tokens.

The result is the same number, expressed in fewer terms. A numeric check on
stack inputs confirms equivalence before it is reported.

## Variants

One base class, `Sym`, takes a `WeightStack` plus the app's symbols and rules
and produces the result object. Each variant overrides one method.

| variant | assumption | simplification |
| --- | --- | --- |
| `linear` | every dictionary operator is linear | flatten, merge equivalent nests, drop near-zero coefficients, regroup over the basis |
| `rewrite` | operators may be non-linear | apply the app's `(pattern, replacement)` rule pairs to the flattened expression, then collect terms |
| `net` | no symbol-level structure is assumed | learn an equivalence-class metric over stacked weight samples with optimal-transport flow matching, then use that metric to merge terms whose weights lie in the same class |

`linear` and `rewrite` need no pretraining; their `pretrain` is the base class's
no-op. `net` needs it, and it is the only variant whose pretrain does anything.

## Rule pairs

Rules are declarative sympy `(pattern, replacement)` pairs in the app's
`_sym.py`:

```python
from sympy import Function, Wild

omega = Function("omega")
w = Wild("w")
rules = [
    (Lap(InvLap(w)), w),
]
```

`space/sym` applies them with `expr.replace(pattern, replacement,
simultaneous=True)`, which handles substitution inside a nest without binding
the outer expression to the wildcard. A rule that would change the value of the
number is not applied; `simplify(rewritten - original)` guards each rule set in
tests.

## Net pretraining

Pretraining is one function in `tokenizer.py`, called from `run_search` before
the search loop, on by default. For `linear` and `rewrite` it does nothing.

For `net` it samples stack inputs and stack weights and evaluates the stack only
— never the closure, never a solver step. That gives a distribution over stack
outputs for a distribution over weights, and an optimal-transport flow model
learns the map between them: a generative model over the stack weights.

That learned model is a metric over weights: two weights whose samples produce
the same distribution of stack outputs are in the same equivalence class.
Simplification then merges terms whose weights fall in one class, which is how
`net` reaches cancellations that no symbol-level rule can express.

Search integration of the learned model is out of scope here.

## Invocation

```yaml
sym:
  name: linear
  rules: apps.qg_apost_bkm._sym   # module path
  threshold: 1e-6
```

`space/sym/config.yaml` supplies the defaults. `run_search` calls
`tokenizer.simplify()` after the search loop and saves both strings as
artifacts, next to the existing weight figures.

## Files

```text
src/space/sym/
    __init__.py       # make_sym registry, Action-style
    base.py           # Sym: WeightStack -> (equation, simplified)
    linear.py         # linearity-assumed flattening and basis shrink
    rewrite.py        # rule-pair rewriting
    net.py            # OT flow pretraining + equivalence-class merging
    config.yaml       # defaults
src/apps/qg_apost_bkm/_sym.py     # the QG app's symbols and rules
src/space/tokenizer.py            # Stack.simplify()
src/search/run_search.py          # pretrain before search, simplify after
docs/space/sym.md
tests/space/test_sym.py
```

## Alternatives

A pure sympy pipeline (build the whole expression symbolically, then
`sp.simplify`) was rejected: `sp.simplify` is slow and its output does not
respect the app's dictionary, so the simplified equation drifts from the
vocabulary. The weight-tensor representation keeps the output anchored to the
app's own operators.

A learned symbolic regressor over the operator names was rejected for the same
reason and because it needs supervision the stack does not produce.

Pretraining a VAE was rejected in favour of optimal-transport flow matching: the
repo already carries an OT-style flow action, so the pretraining objective and
its implementation are shared rather than reinvented.

## Verification

Tests build a `WeightStack` directly, with no solver: exact coefficient values,
threshold cancellation, equivalency merging, rule application with a numeric
guard (`simplify(rewritten - original) == 0`), and that `linear`/`rewrite`
pretraining is a no-op. Registry tests mirror `tests/search/test_action.py`.