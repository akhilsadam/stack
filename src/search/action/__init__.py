from importlib import import_module
from inspect import signature
from pathlib import Path

import torch
from omegaconf import OmegaConf

# from .adjoint import Adjoint
from .base import Action
from .bptt import BPTT
from .bptt_batch import BPTT_Batch
from .bptt_rewind import BPTT_Rewind
# from .bptt_flow import BPTT_Flow
# from .flow import FlowMatching
# from .random_truncated import RandomTruncatedBPTT
# from .smt import SMT
# from .truncated import TruncatedBPTT


def _resolve_action_cls(name: str) -> type[Action]:
    try:
        module = import_module(f"{__package__}.{name}")
    except ModuleNotFoundError as error:
        if error.name != f"{__package__}.{name}":
            raise
        raise ValueError(f"Unknown action: {name}") from error
    return next(
        value for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, Action)
        and value.__module__ == module.__name__
    )

### TODO cleanup config
def make_action(steps, rate, tau, generator=None, adapter=None, **options):
    config = OmegaConf.merge(OmegaConf.load(Path(__file__).with_name("config.yaml")), options)
    action_cls = _resolve_action_cls(config.name)
    if generator is None:
        generator = torch.Generator().manual_seed(config.seed)

    accepted = set(signature(action_cls).parameters)
    static_kwargs = {
        key: val
        for key, val in dict(steps=steps, rate=rate, tau=tau, generator=generator, **config).items()
        if key in accepted
    }
    has_step = "step" in accepted
    has_rstep = "rev_step" in accepted
    has_residual = "residual" in accepted
    has_fmap = 'fmap' in accepted

    def build(current_adapter=adapter) -> Action:
        if current_adapter is None and (has_step or has_residual):
            raise ValueError("adapter is required to bind step/residual")
        call_kwargs = dict(static_kwargs)
        if has_step:
            call_kwargs["step"] = current_adapter.step
        if has_rstep:
            call_kwargs["rev_step"] = current_adapter.rev_step
        if has_residual:
            call_kwargs["residual"] = current_adapter.residual
        if has_fmap:
            call_kwargs['fmap'] = current_adapter.fmap
        if 'reset' in accepted:
            call_kwargs['reset'] = current_adapter.reset
        return action_cls(**call_kwargs)

    return build