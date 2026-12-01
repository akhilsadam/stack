"""The base of simplification: stack weights to an equation.

A stack of L ops reads, per output channel ``o`` of layer ``l``,

    x_{l,o} = a_{l,o} * ( sum_{i,t} W_{l,o,i,t} * T_t(x_{l-1,i}) ) + b_{l,o}

with ``T_t`` dictionary token ``t`` on input channel ``i``, ``a``/``b`` the
affine's scale and shift, and the readout ``R`` combining the top layer's
channels.  :meth:`Sym.equation` composes that into one expression over the
app's own symbols; the weights are the coefficients and the operator nests are
the labels.

One subclass per variant.  Everything shared -- the flattening, the rule
application, the like-term collection, the threshold cancellation -- lives
here, so a variant is one class attribute and at most one method.

This module is solver-agnostic: it reads weights and names, and it never runs
a solver.  ``space/tokenizer.py`` supplies the weights, ``apps/<app>/_sym.py``
supplies the symbols and rules.
"""

from dataclasses import dataclass
import sympy as sp
import torch

__all__ = ["Sym", "Result", "Equation"]


@dataclass
class Equation:
    """A term of the equation: its coefficient and its operator nest."""

    coefficient: sp.Expr
    nest: sp.Expr
    # the weight values behind the term, in stack order; empty when they were
    # not recorded (a term built by hand, or one a rule rewrote)
    weights: tuple = ()

    def __str__(self):
        return str(self.coefficient * self.nest)


@dataclass
class Result:
    """What a variant returns: the equation and its simplified form.

    Both renderings of every expression live side by side: ``equation()`` for
    plain text, ``equation_latex()`` for the LaTeX form a report or a paper
    wants.  They describe the same expression, so a caller picks by purpose
    rather than deriving one from the other.
    """

    expr: sp.Expr
    simplified: sp.Expr
    dropped: tuple = ()

    def equation(self) -> str:
        return str(self.expr)

    def simplified_equation(self) -> str:
        return str(self.simplified)

    def equation_latex(self) -> str:
        return sp.latex(self.expr)

    def simplified_latex(self) -> str:
        return sp.latex(self.simplified)

    def equation_terms(self) -> list:
        return terms(self.expr)

    def equation_terms_latex(self) -> list:
        return [sp.latex(term.coefficient * term.nest)
                for term in self.equation_terms()]

    def simplified_terms(self) -> list:
        return terms(self.simplified)

    def simplified_terms_latex(self) -> list:
        return [sp.latex(term.coefficient * term.nest)
                for term in self.simplified_terms()]

    def cancelled(self) -> int:
        """How many terms the threshold removed."""
        return len(self.dropped)

    def residual(self) -> float:
        """The magnitude the threshold discarded, as a sum of absolutes."""
        return float(sum(abs(float(t.coefficient)) for t in self.dropped))


def terms(expr) -> list:
    """An expression as ``(coefficient, nest)`` pairs, in printed order.

    ``as_coeff_Mul`` splits a term at its leading number, which is what the
    two fields mean -- and the order of that pair is the whole function: the
    coefficient goes in ``coefficient`` and the nest in ``nest``, or the two
    get multiplied back together as a square.
    """
    pairs = [(t.as_coeff_Mul()[0], t.as_coeff_Mul()[1]) for t in
             sp.expand(expr).as_ordered_terms()]
    return [Equation(c, n) for c, n in pairs
            if not c.as_coeff_Mul()[0].is_zero or c != 0]


class Sym:
    """Weights and rules in, equation and simplification out."""

    # the variant's one declaration: whether the dictionary operators compose
    # linearly, which is what lets the flattened terms collect into a basis.
    linear = False

    def __init__(self, weights, names=None, symbols=None, rules=(), threshold=1e-6,
                 input=None, **kwargs):
        self.weights = weights
        # the name list defaults to the weight stack's own vocabulary
        self.names = list(names) if names else list(getattr(weights, "names", []) or [])
        # arity comes with the names, from the same vocabulary: an arity-0
        # name is a dictionary input field and stands alone as a symbol, and
        # anything of a higher arity applies to the stack top and is an
        # operator there.  A name with no recorded arity reads as an operator,
        # which is what a stack that did not carry them always produced.
        self.arity = dict(zip(self.names, getattr(weights, "arities", ()) or ()))
        # a symbol is named; the ones the app leaves unnamed become operators
        self.symbols = {str(s): s for s in (symbols or ())}
        # ``linear``/``rewrite`` may arrive from the shared config as a name,
        # in which case there are no app rules to apply
        self.rules = () if isinstance(rules, str) else list(rules or ())
        self.threshold = float(kwargs.get("threshold", threshold) or 0.0)
        # the carried stack: the app's input field, constant when the stack
        # starts as its default ones.
        self.input = sp.Integer(1) if input is None else sp.sympify(input)
        self.operators = {
            name: sp.Function(name) for name in self.names
            if name not in self.symbols and self.arity.get(name, 1)
        }
        self.symbols.update({
            name: sp.Symbol(name) for name in self.names
            if name not in self.symbols and not self.arity.get(name, 1)
        })

    # ── the equation ─────────────────────────────────────────────────

    def token(self, name, arg):
        """Dictionary token ``name`` on the stack top ``arg``.

        A token the app named is an input field; anything else is an operator
        applied to the top.
        """
        if name in self.symbols:
            return self.symbols[name]
        return self.operators.get(name, sp.Function(name))(arg)

    def flatten(self):
        """Every term of the flattened stack as ``(coefficient, nest, weights)``.

        Each op contributes ``a * sum_t W_t * T_t(x) + b``.  A layer's channel
        is carried as a list of pairs rather than as one expression, because a
        coefficient must never reach an operator's argument: sympy pushes it
        inside the call, and a rule looking for ``Lap(InvLap(x))`` then cannot
        match a term written ``Lap(1.0*InvLap(x))``.  The expression is
        assembled once, at the end.

        The third element is the slice of weight values that produced the term
        -- one per op it passes through, plus the read-out's -- so a variant
        that measures weights rather than names has something to measure.
        """
        w = self.weights
        ops, scales, offsets = w.ops, w.scales, w.offsets
        top = [((sp.Float(1.0), self.input, ()),)] * w.chan_in
        for layer in range(w.n_ops):
            W, a, b = ops[layer], scales[layer], offsets[layer]
            value = []
            for o in range(w.chan_out):
                terms = [(sp.Float(float(b[o])), sp.Integer(1), (float(a[o]),))]
                for i in range(w.chan_in):
                    for t in range(w.n_terms):
                        coefficient = float(W[o, i, t]) * float(a[o])
                        if coefficient == 0:
                            continue
                        # this layer's coefficient times the sub-term's, so a
                        # deeper layer's weights are not lost on the way up --
                        # and it stays outside the operator: a coefficient
                        # inside a call would let sympy push it into the nest,
                        # where no rule can match it
                        slice_ = (float(W[o, i, t]), float(a[o]))
                        for inner, nest, weights in top[i]:
                            terms.append((coefficient * inner,
                                          self.token(self.names[t], nest),
                                          weights + slice_))
                value.append(tuple(terms))
            top = value
        readout = w.readout
        return [
            (sp.Float(float(readout[o, k])) * coefficient, nest,
             weights + (float(readout[o, k]),))
            for o in range(readout.shape[0])
            for k in range(min(len(top), readout.shape[1]))
            for coefficient, nest, weights in top[k]
        ]

    def equation(self) -> sp.Expr:
        """The whole stack flattened through the readout."""
        # the outer ``Mul`` must stay ordinary: an opaque one blocks ``replace``
        # from descending into it, and then no rule can reach the nest inside
        return sp.Add(*[coefficient * nest
                        for coefficient, nest, _ in self.flatten()])

    def term_weights(self, terms):
        """The weight vectors behind ``terms``, one tensor each.

        A term's weights are the slice :meth:`flatten` recorded for it, in the
        order the stack produced them.  Without a recorded slice -- a term the
        rules rewrote, say -- there is nothing to measure.
        """
        return [torch.tensor(t.weights, dtype=torch.float64)
                for t in terms if t.weights]

    def weighted_terms(self, expr) -> list:
        """The expression's terms, with their weights looked up from ``flatten``.

        The equation loses the per-term weights when it is assembled, so a
        term's slice is matched back by nest.  A nest no longer in the
        flattened stack -- one the rules rewrote -- keeps an empty slice.
        """
        recorded = {}
        for coefficient, nest, weights in self.flatten():
            recorded.setdefault(nest, (coefficient, weights))
        return [
            Equation(coefficient, nest, recorded.get(nest, (coefficient, ()))[1])
            for nest, coefficient in (
                (t.as_coeff_Mul()[1], t.as_coeff_Mul()[0])
                for t in sp.expand(expr).as_ordered_terms()
            )
        ]

    # ── the simplification ───────────────────────────────────────────

    def apply_rules(self, expr) -> sp.Expr:
        """The app's ``(pattern, replacement)`` pairs, outermost first."""
        for pattern, replacement in self.rules:
            expr = expr.replace(pattern, replacement, simultaneous=True)
        return expr

    def cancel(self, expr, keep=False):
        """Merge the terms of a linear expression.

        Terms with the same nest become one coefficient, which is the basis
        regrouping: after the rules have merged equivalent nests, two terms
        that are now identical collect.  ``keep`` holds every term at
        threshold zero -- the merge without the cancellation.
        """
        if not self.linear:
            return expr, ()
        merged, dropped = {}, []
        for term in sp.expand(expr).as_ordered_terms():
            coefficient, nest = term.as_coeff_Mul()
            magnitude = abs(float(coefficient))
            if keep or magnitude > self.threshold:
                merged[nest] = merged.get(nest, 0) + coefficient
            else:
                dropped.append(Equation(coefficient, nest))
        return sp.Add(*[c * n for n, c in merged.items()]), tuple(dropped)

    def cancel_each(self, expr):
        """Threshold each summand, without collecting anything.

        The terms stay terms of a non-linear expression, so the expansion
        must not chase a rewritten form the rules did not ask for, and two
        nests are never merged just because they are spelled alike.
        """
        expanded = sp.expand(expr)
        if expanded == expr or not self.threshold:
            return expr, ()
        kept, dropped = [], []
        for term in expanded.as_ordered_terms():
            coefficient, nest = term.as_coeff_Mul()
            (kept if abs(float(coefficient)) > self.threshold else dropped).append(
                Equation(coefficient, nest)
            )
        return sp.Add(*[t.coefficient * t.nest for t in kept]), tuple(dropped)

    def simplify(self) -> Result:
        expr = self.equation()
        shrunk = self.apply_rules(expr)
        simplified, dropped = self.cancel(shrunk)
        return Result(expr=expr, simplified=sp.expand(simplified), dropped=dropped)

    # ── pretraining ──────────────────────────────────────────────────

    def pretrain(self, stack=None, **kwargs):
        """Learn what the variant needs before search.  A no-op here."""
        return None

    def __call__(self, weights=None) -> Result:
        if weights is not None:
            self.weights = weights
        return self.simplify()