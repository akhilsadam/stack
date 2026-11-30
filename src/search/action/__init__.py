from importlib import import_module
from inspect import signature
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .adjoint import Adjoint
from .base import Action
from .bptt import BPTT
from .flow import FlowMatching
from .random_truncated import RandomTruncatedBPTT
from .smt import SMT
from .truncated import TruncatedBPTT


def make_action(adapter, steps, rate, tau, generator=None, **options):
    config = OmegaConf.merge(OmegaConf.load(Path(__file__).with_name("config.yaml")), options)
    name = config.name
    try:
        module = import_module(f"{__package__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.{name}":
            raise
        raise ValueError(f"Unknown action: {name}") from error
    action = next(
        value for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, Action)
        and value.__module__ == module.__name__
    )
    if generator is None:
        generator = torch.Generator().manual_seed(config.seed)
    available = dict(
        step=adapter.step, residual=adapter.residual, steps=steps,
        rate=rate, tau=tau, generator=generator, **config,
    )
    kwargs = {key: available[key] for key in signature(action).parameters if key in available}
    return action(**kwargs)


__all__ = [
    "Action", "Adjoint", "BPTT", "FlowMatching", "RandomTruncatedBPTT",
    "SMT", "TruncatedBPTT", "make_action",
]
