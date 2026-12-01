# Stack simplification

A trained stack is a list of learned weight matrices that nobody can read as an
equation. `space/sym` reads those weights back as one expression over the app's
own dictionary, and returns a shorter version of the same expression.

```
weights ──▶ flatten ──▶ apply rules ──▶ cancel / merge ──▶ equation, simplified
```

## The equation

A stack of `L` ops reads, per output channel `o` of layer `l`,

```
x_{l,o} = a_{l,o} * ( Σ_{i,t} W_{l,o,i,t} * T_t(x_{l-1,i}) ) + b_{l,o}
```

with `T_t` dictionary token `t` on input channel `i`, `a`/`b` the affine's scale
and shift, and the read-out `R` mixing the top layer's channels into the output.
The coefficients are the weights; the operator nests are the labels. `space/sym`
never runs a solver and imports no app.

Which name is which is read off the vocabulary, by arity: a token of arity 0 is
the stack's own input field and stands alone as a symbol (`omega`, not
`omega(something)`); any token of a higher arity applies to the stack top and is
a function there. `make_static_token` carries the sympy object it derived from
that arity, so the dictionary the stack trained on answers the question once and
`space/sym` reads the answer back. `_sym.py` therefore holds only the rules the
vocabulary cannot supply.

## The three variants

| name | assumes | shortens by |
|---|---|---|
| `linear` | every dictionary operator composes linearly | cancelling basis terms |
| `rewrite` | nothing about linearity | the app's `(pattern, replacement)` pairs |
| `net` | nothing; learns it | equivalence classes over stack behaviour |

They are one class apart. `Sym` (`base.py`) owns the flattening, the rule
application, the like-term collection, and the threshold cancellation;
`linear.py` sets `linear = True`, `rewrite.py` leaves it `False`, and `net.py`
adds the pretraining and the learned merge.

## linear

Linearity is what makes the whole stack one `Add` of terms — each a coefficient
times a nest of operators on an input field — so the layer's channels merge
instead of expanding, and two terms that differ only by an equivalent nest
collect into one coefficient. That is the basis shrink: an op whose column is
all zeros contributes nothing and drops out on its own, and `Lap` after
`InvLap` becomes the identity under the app's equivalency rules.

The number is unchanged; the expression is only regrouped.

## rewrite

The same rule pairs, without the associativity that lets terms collect: a
non-linear token keeps its operands in order. This is the variant for an app
whose vocabulary carries `square`, `jacobian`, or any other non-linear token —
the app declares the rewrites, and this class applies them.

## net

The only variant that reads the weights rather than their names. It pretrains an
optimal-transport flow from a noise sample to the stack's weights, evaluating
the stack only (no closure, no solver step). The learned model supplies a
distance between two weight vectors, so two terms whose weights it takes to the
same place are one equivalence class — the behavioural form of what `linear` can
only see through equivalency rules.

The tolerance is relative to the spread of the weights in play, not a fixed
number, so the same setting works across stacks of different scales.

## Configuration

`space/sym/config.yaml` supplies the defaults; an app overrides them in its own
`config.yaml`:

```yaml
sym:
  name: linear            # or rewrite, or net
  app: apps.qg_apost_bkm._sym   # the app's symbols and rules
```

`app` names a module exporting `app_sym(**options)` — the app's symbols, rule
pairs, and operator names. Those are Python objects OmegaConf cannot carry, so
they travel by hand rather than through the config.

## Invocation

`Stack.pretrain()` is called before the search loop, by default, from
`run_search.py`. The search loop needs no knowledge of which variant is active:
`linear` and `rewrite` have nothing to learn, so the simplifier itself returns
`None` and the call is a no-op for them.

`Stack.simplify()` runs after training and saves the equation and its simplified
form as run artifacts next to the weight figures (`sym_equation`,
`sym_simplified`, and the per-term `sym_terms`).

## The two notations

Every expression renders two ways, and they are not derived from one another —
`Result` carries both, because they answer different readers:

| method | form | for |
|---|---|---|
| `equation()` / `simplified_equation()` | `str` | a log line or a diff |
| `equation_latex()` / `simplified_latex()` | LaTeX | a report or a paper |
| `equation_terms()` / `simplified_terms()` | `(coefficient, nest)` pairs | the term count |
| `equation_terms_latex()` / `simplified_terms_latex()` | LaTeX, per term | a table of terms |

`run_search.py` saves both notations of the equation and its simplification
(`sym_equation`, `sym_equation_latex`, `sym_simplified`, `sym_simplified_latex`).

A term's two fields are the coefficient and the operator nest — the split
`as_coeff_Mul` makes — so `coefficient * nest` reproduces the term. The order is
the whole contract: swapping them squares the operand, `1.75*omega` becomes
`1.75*omega**2`, and anything reading `coefficient` (such as `residual()`)
sums the wrong quantity.

## Files

```text
src/space/sym/__init__.py   # make_sym registry and app_sym, Action-style
src/space/sym/base.py       # Sym: flattening, rules, cancellation
src/space/sym/linear.py     # linearity assumed, basis shrink
src/space/sym/rewrite.py    # rule-pair rewriting
src/space/sym/net.py        # OT flow pretraining, learned merge
src/space/sym/config.yaml   # defaults
src/apps/qg_apost_bkm/_sym.py     # the QG app's symbols and rules
src/space/tokenizer.py            # Stack.pretrain/simplify
src/search/run_search.py          # pretrain before search, save after
tests/space/test_sym.py           # equation, linear, rewrite, threshold, registry
tests/space/test_sym_net.py       # pretraining, the flow's distance, the merge
tests/space/test_sym_tokenizer.py # the tokenizer hook and the defaults
```

## Testing without a solver

Tests build a `WeightStack` directly (`space.plot.data`), so no app and no
`qg` solver is needed: exact coefficient values, threshold cancellation,
equivalency merging, rule application, and that `linear`/`rewrite` pretraining
is a no-op. The glue (`test_sym_tokenizer.py`) builds a real `Stack` from the
app's own config, which is why it is the only one that imports an app.

```
PYTHONPATH=src .venv/bin/python -m pytest tests -q
```