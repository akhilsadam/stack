"""Simplification of a trained stack: weights in, equation out.

Three variants share :class:`space.sym.base.Sym` and are selected by name from
``space/sym/config.yaml``, the way ``search/action`` selects a solver action.

- ``linear`` assumes the dictionary operators compose linearly, so the whole
  stack flattens into one ``Add`` and the basis shrinks.
- ``rewrite`` applies the app's ``(pattern, replacement)`` pairs and assumes
  nothing about linearity.
- ``net`` pretrains a flow over the stack weights and simplifies with the
  equivalence classes it learns.

The app supplies its symbols and rules through ``apps/<app>/_sym.py``; this
package never imports an app.  The tokenizer supplies the weights.
"""

from importlib import import_module
from inspect import signature
from pathlib import Path

from omegaconf import OmegaConf

from .base import Equation, Result, Sym
from .linear import LinearSym
from .net import NetSym, WeightFlow, pretrain
from .rewrite import RewriteSym

__all__ = [
    "Sym", "Result", "Equation", "LinearSym", "RewriteSym", "NetSym",
    "WeightFlow", "pretrain", "make_sym", "app_sym",
]


_PRIMITIVE = (str, int, float, bool)


def app_sym(path=None, **options):
    """The sym options an app supplies, by dotted module path.

    ``apps/<app>/_sym.py`` exports ``app_sym(**options)`` with the app's
    symbols, rules, and operator names.  If it does not, the module is
    inspected for standard declarations -- ``rules``, ``LINEAR``/``linear``,
    ``ABELIAN``/``abelian`` -- so an app directory carries no boilerplate.
    The module is named in the app's config, so this package imports no app
    itself -- ``make_action`` takes its adapter the same way.
    """
    if not path:
        return dict(options)
    module = import_module(path)
    loader = getattr(module, "app_sym", None)
    if loader is not None:
        data = loader(**options)
    else:
        # boilerplate-free fallback: inspect the module for its declarations
        data = {
            "rules": getattr(module, "rules", ()),
            "linear": getattr(module, "LINEAR", getattr(module, "linear", ())),
            "abelian": getattr(module, "ABELIAN", getattr(module, "abelian", ())),
            "nonlinear": getattr(module, "NONLINEAR", getattr(module, "nonlinear", ())),
        }
    # an option the app leaves unset (``None``) must not shadow what the caller
    # passed -- the weight bundle above all
    return {k: v for k, v in {**data, **options}.items() if v is not None}


def make_sym(**options):
    """The sym variant for a config name.

    ``config.yaml`` holds the primitives; the app's ``_sym.py`` returns its
    symbols, rules, and names beside them, which are Python objects OmegaConf
    cannot carry -- they are merged by hand around it rather than through it.
    The class is discovered from the module filename, exactly as
    ``make_action`` does, and only receives the parameters it declares.
    """
    defaults = OmegaConf.load(Path(__file__).with_name("config.yaml"))
    # the app is named, not imported: its own loader runs first and the shared
    # defaults then fill only what it left out
    app = app_sym(options.pop("app", None), **options)
    # the app's own objects -- symbols, the rule pairs, the weight bundle --
    # bypass OmegaConf, which cannot carry them
    objects = {k: v for k, v in app.items() if not isinstance(v, _PRIMITIVE)}
    config = OmegaConf.merge(
        defaults, {k: v for k, v in app.items() if k not in objects}
    )
    name = config.get("name", "linear")
    try:
        module = import_module(f"{__package__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.{name}":
            raise
        raise ValueError(f"Unknown sym variant: {name}") from error
    variant = next(
        value for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, Sym)
        and value.__module__ == module.__name__
    )
    known = signature(variant).parameters
    # the app's values win over the shared config's, objects and primitives
    # alike; the config then fills only what the app left out
    kwargs = {key: config[key] for key in known if key in config and key not in app}
    kwargs.update({key: app[key] for key in known if key in app})
    return variant(**kwargs)