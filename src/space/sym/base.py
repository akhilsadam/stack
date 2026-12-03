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
supplies the rules -- written against a :class:`Context` this module derives
from the vocabulary, so the app names a rule's operands the way the stack does.
"""

from dataclasses import dataclass
import sympy as sp
import torch

__all__ = ["Sym", "Result", "Equation", "Context"]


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



# a pass that never settles would hang the caller, so the loop is bounded; the
# app's own rules are the only thing that can make it deep, and a bounded one
# that hits the bound returns where it got to rather than raising
_MAX_PASSES = 32

# what a "constant" is, for the scaling homomorphism: a purely numeric
# expression with no free symbols.  A symbol the app did not declare linear is
# not a scalar however number-like it looks, so the exclusion is what keeps
# ``L(c*x)`` from being pulled apart when ``c`` is a field the app means to
# keep inside the operator.
_SCALAR = sp.Wild("scalar", properties=[lambda expr: bool(expr.is_number)])


def linearity_rules(ctx) -> list:
    """The rules a linear-operator declaration derives, no pattern required.

    An operator the app declared linear gets two rules -- distribute over a
    sum, and pull a constant scalar out -- which are the homomorphism itself,
    so an app declares ``linear=["lap"]`` once and never writes either rule.
    The scalar is restricted to `_SCALAR`: a bare wildcard would let a rule
    pull an input field out of an operator, which is not linearity and would
    rewrite the number.
    """
    pairs = []
    argument = sp.Wild("argument")
    for name in sorted(ctx.linear_ops):
        op = ctx.operators[name]
        pairs.append((op(_SCALAR * argument), _SCALAR * op(argument)))
        left, right = sp.Wild("left"), sp.Wild("right")
        pairs.append((op(left + right), op(left) + op(right)))
    return pairs


def commutator_rules(ctx) -> list:
    """The rules a commuting-pair declaration derives.

    A pair the app did *not* declare to commute keeps its order: nothing is
    emitted for it, because the swap it stands for is the one identity a
    non-commuting pair does not have.  A pair the app did declare gets its
    swap, so ``A(B(x))`` and ``B(A(x))`` collect into one term under
    ``linear`` without the app writing the pair.
    """
    pairs = []
    for pair in sorted(ctx.commutators, key=sorted):
        first, second = sorted(pair)
        if first not in ctx.operators or second not in ctx.operators:
            continue
        left, right = sp.Wild("left"), sp.Wild("right")
        swapped = (ctx.operators[second](ctx.operators[first](left)),)
        pairs.append((swapped[0], ctx.operators[first](ctx.operators[second](left))))
    return pairs

class Context:
    """The vocabulary a rule set is written against.

    ``ctx.omega`` is the symbol the vocabulary's arity-0 ``omega`` stands for,
    ``ctx.lap`` the operator its arity-1 ``lap`` composes -- so an app writes
    its rules in the names the stack trained on rather than restating them.
    Everything is derived from the same weights, by the same arity rule that
    builds the equation, so a rule's pattern matches the nest the equation
    builds.

    ``ctx.linear_ops`` and ``ctx.commutators`` record what the app declared
    about them; both are read by :meth:`Sym.apply_rules` to derive the rules
    that need no pattern, and neither is required.  They are named apart from
    the variant's own ``linear`` flag so a context and a variant never mean
    the same word two ways.
    """

    # not every name here is safe as an attribute (``and``, ``class``); the
    # dictionaries carry them all, and attribute access is a convention for
    # the ordinary ones.
    def __init__(self, symbols=None, operators=None, linear=(), abelian=(), **extra):
        self.symbols = dict(symbols or {})
        self.operators = dict(operators or {})
        # the operators the app declared linear: pull a constant out, and
        # distribute over a sum.  A name absent from both is left alone, which
        # is what lets the app declare only the ones it means.
        self.linear_ops = frozenset(
            name for name in (linear or ()) if name in self.operators
        )
        # the pairs the app declared to commute.  Order is irrelevant, so the
        # pair is stored as a set and looked up either way.
        self.commutators = set()
        for left, right in (abelian or ()):
            self.commutators.add(frozenset((left, right)))

    def __getattr__(self, name):
        try:
            found = self.symbols.get(name) or self.operators.get(name)
        except AttributeError:  # not yet populated during unpickling
            raise AttributeError(name) from None
        return found

    def token(self, name):
        """The object the name ``name`` stands for, or ``None`` if neither."""
        return self.symbols.get(name) or self.operators.get(name)

    def is_linear(self, name) -> bool:
        """Whether the app declared this operator linear."""
        return name in self.linear_ops

    def commutes(self, left, right) -> bool:
        """Whether the app declared these two operators to commute."""
        return frozenset((left, right)) in self.commutators


class Sym:
    """Weights and rules in, equation and simplification out."""


    # the variant's one declaration: whether the dictionary operators compose
    # linearly, which is what lets the flattened terms collect into a basis.
    # All operators in the current vocabulary are linear, so coefficients can
    # be propagated out of operator nests; that is why ``LinearSym`` is the
    # default variant.  A future non-linear token (``square``, ``jacobian``)
    # must be declared in ``NONLINEAR`` so this variant can fall back.
    linear = False

    def __init__(self, weights, names=None, symbols=None, rules=(), threshold=1e-6,
                 input=None, linear=(), abelian=(), nonlinear=(), **kwargs):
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
        # ``rules`` is either a list of ``(pattern, replacement)`` pairs or a
        # callable handed the context -- see :meth:`Sym.context` -- that
        # returns them.  ``linear``/``rewrite`` may arrive from the shared
        # config as a name, in which case there are no app rules to apply.
        self.rules = rules if callable(rules) else (
            () if isinstance(rules, str) else list(rules or ())
        )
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
        # what the app declared about its operators: which are linear, and
        # which pairs commute.  ``linear`` as a bare boolean is the variant's
        # own blanket assumption -- every operator linear -- and is kept
        # separate from a name list so the two never collide.
        self.linearity = [n for n in (linear or ()) if n in self.operators]
        self.commutators = [
            frozenset(pair) for pair in (abelian or ()) if len(pair) == 2
        ]
        if isinstance(linear, bool) and linear:
            self.linearity = [n for n, a in self.arity.items() if a]
        # the app may explicitly declare non-linear tokens; this is the
        # negative declaration that lets ``LinearSym`` know to fall back
        self.nonlinearity = frozenset(
            name for name in (nonlinear or ()) if name in self.operators
        )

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
        # a feature-learning read-out carries a *spatial field* per channel
        # pair: R[o, k] is not one scalar but a map over space, so the output is
        # ``sum_k R[o,k](x) * top[k](x)`` -- a per-pixel modulation, not a
        # constant.  Collapsing it to a spatial mean would assert the output is
        # ``sum_k mean(R[o,k]) * top[k]``, which is a different (and wrong)
        # function for a spatial stack.
        #
        # So each spatial channel pair enters the equation as its own scalar
        # *field* variable ``delta[o, k]`` (j the output channel, i the input
        # feature): an indexed symbol standing for the per-pixel read-out
        # coefficient.  The equation then reads ``delta[o,k] * <nest>``, which
        # is exact for the spatial read-out and reduces to the plain scalar
        # read-out when ``delta`` is spatially constant.  The field itself is
        # what the projection plot draws as a heatmap.
        spatial_readout = readout.dim() > 2
        if spatial_readout:
            # ``delta`` is a Greek letter; sympy's pretty-printer writes the
            # LaTeX ``\delta_{o,k}`` when the base carries it, which is what
            # the plot's mathtext renderer reads off the label.
            delta = sp.IndexedBase(r"\delta")
        return [
            (
                (delta[o, k] if spatial_readout
                 else sp.Float(float(readout[o, k]))) * coefficient,
                nest,
                weights + (float(readout.flatten(2).mean(-1)[o, k])
                           if spatial_readout else float(readout[o, k]),),
            )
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

    def context(self) -> Context:
        """The vocabulary the rules are written against.

        Built once per application, not per rule: the symbols and operators
        are already singletons, so the context is a view over them rather than
        a copy.  An app may declare which operators are linear and which pairs
        commute alongside its rules; the app supplies them, and they default
        to the declarations it made -- see ``linearity`` and ``commutators``.
        """
        return Context(
            symbols=self.symbols,
            operators=self.operators,
            linear=self.linearity,
            abelian=self.commutators,
        )

    def apply_rules(self, expr) -> sp.Expr:
        """The app's rules, applied to a fixed point.

        One pass, not two.  A rule set is either a list of pairs or a callable
        handed the context, which is what lets a rule name ``ctx.omega`` and
        ``ctx.lap`` rather than building a symbol to match one.  Its pairs,
        the pairs the app's linearity declaration derives, and the pairs its
        commuting declarations derive, are all applied outermost first in a
        single loop until the expression stops changing -- so one rule's
        output is another's input, which two separate passes never allowed,
        and a homomorphism that needs a rewrite's result still runs.
        """
        ctx = self.context()
        try:
            pairs = self.rules(ctx) if callable(self.rules) else list(self.rules or [])
        except (TypeError, AttributeError):
            # the app's rule set references a name the vocabulary does not
            # carry; skip it rather than crash
            pairs = []
        # a rule that names a symbol or operator the vocabulary does not
        # carry can never match, so it is dropped before the loop rather than
        # crashing on a ``None`` argument
        known = set(ctx.symbols) | set(ctx.operators)

        def _known(atom):
            """Whether this atom names something the vocabulary carries."""
            if isinstance(atom, sp.Wild):
                # pattern variables are not vocabulary tokens
                return True
            if isinstance(atom, sp.Symbol):
                return str(atom) in known
            if isinstance(atom, sp.Function):
                # an applied function's name is its class name, not its str
                return atom.func.__name__ in known
            return True

        pairs = [
            (pattern, replacement) for pattern, replacement in pairs
            if all(_known(atom) for atom in sp.preorder_traversal(pattern))
        ]
        for derived in (linearity_rules(ctx), commutator_rules(ctx)):
            pairs = pairs + list(derived or [])
        # a rule applied forever never settles: the fixed point is the guard
        for _ in range(_MAX_PASSES):
            before = expr
            for pattern, replacement in pairs:
                expr = expr.replace(pattern, replacement, simultaneous=True)
            if expr == before:
                return expr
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
        simplified = sp.expand(simplified)
        # factor the spatial read-out fields out: every term that shares a
        # ``delta[o,k]`` collects under one instance of it, so the equation
        # reads ``delta[0,0] * (c1*omega + c2*lap(omega)) + ...`` rather than
        # repeating the field on every summand.  Non-spatial equations carry no
        # ``delta`` atoms, so ``collect`` leaves them untouched.
        deltas = sorted(simplified.atoms(sp.Indexed), key=str)
        if deltas:
            simplified = sp.collect(simplified, deltas)
        return Result(expr=expr, simplified=simplified, dropped=dropped)

    # ── pretraining ──────────────────────────────────────────────────

    def pretrain(self, stack=None, **kwargs):
        """Learn what the variant needs before search.  A no-op here."""
        return None

    def __call__(self, weights=None) -> Result:
        if weights is not None:
            self.weights = weights
        return self.simplify()