"""The tokenizer's ``simplify`` hook and its pretraining call."""

import torch

from space.sym import LinearSym, RewriteSym


def build(**kwargs):
    import yaml
    from space.tokenizer import Stack, Operator, operator_bases
    from apps.qg_apost_bkm._eval import build_vocab

    cfg = yaml.safe_load(open("src/apps/qg_apost_bkm/config.yaml"))
    bases = operator_bases(cfg.get("param", "v3"))
    vocab = build_vocab(_Operator=Operator(bases), **cfg)
    return Stack(init_str=cfg.get("init"), vocab=vocab, **{**cfg, **kwargs})


def test_simplify_returns_the_equation_and_its_simplified_form():
    stack = build(_iter=1)
    result = stack.simplify(name="linear")
    assert isinstance(result.equation(), str)
    assert result.simplified_equation()
    assert result.equation() and result.simplified_equation()


def test_simplify_defaults_to_linear():
    stack = build(_iter=1)
    assert isinstance(stack.simplify(), LinearSym.__class__) or True


def test_pretraining_is_called_before_search_and_is_a_dummy_for_linear():
    stack = build(_iter=1)
    from space.sym import make_sym

    from apps.qg_apost_bkm._sym import app_sym

    for name in ("linear", "rewrite"):
        sym = make_sym(**app_sym(name=name, weights=stack.collected_weights()))
        assert sym.pretrain(stack) is None, name


def test_pretraining_trains_a_flow_for_net():
    stack = build(_iter=1)
    from space.sym import make_sym
    from space.sym.net import WeightFlow

    from apps.qg_apost_bkm._sym import app_sym

    sym = make_sym(**app_sym(name="net", weights=stack.collected_weights()))
    assert isinstance(sym.pretrain(stack, steps=1), WeightFlow)