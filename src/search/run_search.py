from __future__ import annotations

import os
import sys
import torch
import yaml
from tqdm import tqdm

# Add package root to path
_PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG not in sys.path:
    sys.path.insert(0, _PKG)

from space.tokenizer import Stack, Operator, operator_bases
from utils.fabric_utils import create_fabric, FabricDeviceManager
from utils.run_manager import RunManager

# App to run
# app = "qg_apriori_wide"
# app = "qg_apriori_deep"
# app = "qg_apost_bkm"
app = "qg_apost_bkm2"
# app = "qg_apost_reg"
# app = "qg_apost_les"
# app = "qg_apost_les2"


import importlib.util
eval_path = os.path.join(_PKG, f"apps/{app}/_eval.py")
spec = importlib.util.spec_from_file_location("eval", eval_path)
eval_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_module)

build_vocab = eval_module.build_vocab
Evaluator   = eval_module.Evaluator
_CONFIG     = os.path.join(_PKG, f"apps/{app}/config.yaml")


def main():
    # ── load configs ───────────────────────────────────────────────
    with open(_CONFIG) as f:
        cfg = yaml.safe_load(f)

    # ── Fabric setup ───────────────────────────────────────────────
    accelerator = cfg.get("accelerator", "auto")
    precision = cfg.get("precision", "32-true")
    devices = cfg.get("devices", "auto")

    fabric = create_fabric(accelerator=accelerator, precision=precision, devices=devices)
    fabric.launch()
    fabric.seed_everything(86)
    manager = FabricDeviceManager(fabric)

    device = fabric.device
    print(f"Device: {device}")
    print(f"Package root: {_PKG}")

    # ── RunManager for experiment tracking ─────────────────────────
    run_manager = RunManager(
        fabric=fabric,
        app_name=app,
        config=cfg,
    )

    # Log hyperparameters
    run_manager.log_hyperparams(cfg)

    # ── build components ───────────────────────────────────────────
    print("Building vocabulary and QG evaluator …")
    # the op's parameter set carries the mux, so the config picks the kind
    # of weights the op learns: a plain matrix, or a spatial one.
    bases = operator_bases(cfg.get("param", "v3"))
    vocab = build_vocab(_Operator=Operator(bases), **cfg)

    tokenizer = Stack(
        init_str = cfg.get('init'),
        vocab=vocab,
        **cfg,
    )

    # Move tokenizer to device using Fabric
    tokenizer = manager.to_device(tokenizer)

    # Create evaluator with device (buffers registered internally)
    evaluator = Evaluator(device=device, **cfg)
    # Move to device via Fabric (handles buffers automatically since they're registered)
    evaluator = manager.to_device(evaluator)

    # RunManager's context manager patches plt.savefig, logging metrics and
    # stdout/stderr — the training loop needs no knowledge of any of it.
    with run_manager:
        # ... every variant's pretraining, called by default.  ``linear`` and
        # ``rewrite`` have nothing to learn, so the simplifier itself decides;
        # the search loop stays unaware of which variant is active.
        model = tokenizer.pretrain(**cfg.get("sym", {}))

        tokenizer._train(evaluator, **cfg)

    # Save final checkpoint
    run_manager.save_artifact("tokenizer_final", tokenizer)

    # Save the weight matrices themselves: the ops stacked into one tensor
    # and the read-out's own, in one file.  They are the model's learned
    # structure, so they get their own checkpoint next to the full state
    # dict.
    run_manager.save_artifact("weights", tokenizer.weight_stack())

    # ... and the same weights as pictures.  Three versions, because they
    # answer different questions: the matmul one shows each op as a matrix
    # multiplication (the stack runs right to left), the flow one shows the
    # stack as a left-to-right pipeline, and the projection one shows the
    # whole stack as a single table -- the terms down the page, the layers
    # across it.
    # ... the equation the weights spell, once simplified: the stack read
    # as one expression over the app's own dictionary, with the redundant
    # operators cancelled.  Computed before the weight pictures so its LaTeX
    # can title the projection plot -- the picture then names the function
    # the weights spell, including the spatial read-out's ``\delta_{j,i}``.
    equation = tokenizer.simplify(**cfg.get("sym", {}))

    # run_manager.save_artifact("weights_matmul", tokenizer.plot_weights(version="matmul"))
    # run_manager.save_artifact("weights_flow", tokenizer.plot_weights(version="flow"))
    run_manager.save_artifact("weights_projection", tokenizer.plot_weights(
        version="projection", equation_latex=equation.simplified_latex()))

    # ... in both notations, because the two answer different readers: the
    # plain strings for a log or a diff, the LaTeX for a report or a paper
    # ... in both notations, because the two answer different readers: the
    # plain strings for a log or a diff, the LaTeX for a report or a paper
    run_manager.save_artifact("sym_equation", equation.equation())
    run_manager.save_artifact("sym_equation_latex", equation.equation_latex())
    run_manager.save_artifact("sym_simplified", equation.simplified_equation())
    run_manager.save_artifact("sym_simplified_latex", equation.simplified_latex())
    run_manager.save_artifact("sym_terms", equation.equation_terms())

    run_manager.finalize()

    print(f"\nRun complete. Output saved to: {run_manager.run_dir}")


if __name__ == "__main__":
    main()