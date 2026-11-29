# Reproducibility & GPU Support Guide

## Quick Start

### CPU (deterministic)
```bash
python -m search.run_search
```

### GPU (auto-detect)
```bash
python -m search.run_search
# Or explicitly:
ACCELERATOR=cuda python -m search.run_search
```

### Mixed Precision (FP16)
```bash
PRECISION=16-mixed python -m search.run_search
```

### BF16 (Ampere+ GPUs)
```bash
PRECISION=bf16-mixed python -m search.run_search
```

## Configuration

Add to your app's `config.yaml`:

```yaml
seed: 42
deterministic: true       # Enable torch deterministic algorithms
accelerator: "auto"       # auto, cpu, cuda, mps
precision: "32-true"      # 32-true, 16-mixed, bf16-mixed, 64-true
```

## Output Structure

Each run creates:

```
_output/
└── qg_apriori_deep/
    └── 2026-11-27_14-30-00_abc123def/
        ├── config.yaml           # Resolved configuration
        ├── git_metadata.json     # Commit, branch, diff, dirty status
        ├── config_hash.txt       # SHA256 of config for change detection
        ├── metrics/              # CSV logs from CSVLogger
        │   └── metrics.csv
        ├── tb/                   # TensorBoard logs
        │   └── events.out.tfevents...
        └── artifacts/
            ├── manifest.json     # Artifact index with SHA256 hashes
            ├── final_model.pt    # Model checkpoint
            └── y_hat_*.png       # Training plots
```

## Reproducibility

- Same seed + `deterministic=True` → bitwise identical results (CPU)
- GPU determinism requires `CUBLAS_WORKSPACE_CONFIG=:4096:8` (set automatically)
- Config hash allows detecting parameter changes between runs
- Git metadata tracks exact code state

## Checkpointing

```python
# Save
manager.save_checkpoint("checkpoint.pt", model, optimizer, {"step": 1000})

# Load
state = manager.load_checkpoint("checkpoint.pt", model, optimizer)
print(state["step"])  # 1000
```

## Multi-GPU (DDP)

```bash
torchrun --nproc_per_node=4 -m search.run_search
```

Fabric handles DDP automatically - no code changes needed.

## API Reference

### FabricDeviceManager

```python
from src.utils.fabric_utils import create_fabric, FabricDeviceManager

fabric = create_fabric(accelerator="auto", precision="32-true")
fabric.launch()

manager = FabricDeviceManager(fabric)

# Move model to device
model = manager.to_device(model)

# Register buffers (automatically placed on correct device)
manager.register_buffer(model, "my_buffer", torch.zeros(10))

# Setup optimizer (handles precision scaling, DDP)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
optimizer = manager.setup_optimizer(optimizer)

# Training step
loss = compute_loss()
manager.backward(loss)  # Handles mixed precision
manager.clip_gradients(model, optimizer, max_norm=1.0)
optimizer.step()

# Checkpointing
manager.save_checkpoint("ckpt.pt", model, optimizer, {"step": 100})
state = manager.load_checkpoint("ckpt.pt", model, optimizer)
```

### RunManager

`RunManager` is a context manager. Inside the block it patches the global
entry points the training loop touches, so no plumbing is needed in the
training code itself:

```python
from src.utils.run_manager import RunManager

run_manager = RunManager(
    fabric=fabric,
    app_name="my_experiment",
    config={"lr": 1e-3, "batch_size": 32},
)
run_manager.log_hyperparams({"lr": 1e-3, "model": "transformer"})

with run_manager:
    tokenizer._train(evaluator, **cfg)   # no fabric / manager / run_manager args

# Outside the block you can still log explicitly
run_manager.log_metrics({"loss": 0.5, "acc": 0.9}, step=10)
run_manager.save_artifact("model", model, step=100)
run_manager.save_artifact("plot", fig, step=50)
run_manager.save_artifact("results", {"metrics": {...}}, step=100)
run_manager.finalize()
```

Inside `with run_manager:` the following are patched automatically:

| What | Effect |
|------|--------|
| `plt.savefig("foo.png")` | Writes to `<run_dir>/artifacts/foo.png` (original filename kept) and records it in the manifest |
| `logger.info(msg, extra={"metrics": {...}, "step": n})` | Metrics are appended to `metrics/metrics.csv` |
| `print(...)` / `sys.stdout` | Tee'd to the console and captured to `artifacts/stdout.txt` |
| `sys.stderr` | Captured to `artifacts/stderr.txt` |

So evaluators keep calling `plt.savefig("y_hat_{iter}.png")` as before — only
the destination changes.

### Stack Tokenizer Integration

`_train` takes only the evaluator and its own hyperparameters. Device
placement, metric logging, and artifact capture are all ambient:

```python
tokenizer._train(evaluator, **cfg)
```

To emit metrics from your own code, use the standard logging `extra` convention:

```python
logger.info("", extra={"metrics": {"loss": 0.5}, "step": 10})
```

### Evaluator Device Awareness

Evaluators should accept a `device` parameter for proper tensor placement:

```python
evaluator = Evaluator(device=fabric.device, **cfg)
evaluator = manager.to_device(evaluator)
```

## Output Layout

```
_output/{app_name}/{YYYY-MM-DD_HH-MM-SS}_{git_short_hash}/
├── config.yaml            # resolved config
├── hyperparameters.yaml
├── git_metadata.json      # commit, branch, dirty, diff, remote
├── git_diff.patch         # full git diff, human readable
├── app_hash.txt           # SHA256 of the whole app directory
├── app_file_hashes.txt    # per-file SHA256
├── metrics/metrics.csv
└── artifacts/
    ├── manifest.json      # SHA256 per artifact
    ├── stdout.txt
    ├── stderr.txt
    ├── y_hat_0.png        # plots, original filenames
    ├── tokenizer_final.pt # the whole model
    ├── weights.pt         # the collected weight matrices (two tensors)
    ├── weights_matmul.png # the stack as a chain of matrix multiplications
    ├── weights_flow.png   # the stack as a left-to-right pipeline
    └── weights_projection.png # the whole stack as one table
```

`weights.pt` holds the learned structure on its own, as **two tensors**:

| tensor    | shape                                    | what it is                                    |
|-----------|------------------------------------------|-----------------------------------------------|
| `ops`     | `(n_ops, n_terms, chan, chan)`           | every op's mux matrix, stacked on a new axis  |
| `readout` | `(chan, chan, 1)`                        | the read-out's own matrix                     |

The ops all share the mux's shape, so they stack without any padding.  The
read-out is kept apart because it is not one of the layers: it flattens the
whole stack into a single output, and its *terms* are the stack's channels
rather than the vocabulary's terms.  A spatial mux's matrix carries its
spatial axes too, so `ops` becomes
`(n_ops, n_terms, chan, chan, *spatial)`.

Load it with:

```python
w = torch.load("artifacts/weights.pt")
w["ops"]      # (n_ops, n_terms, chan, chan)
w["readout"]  # (chan, chan, 1)
```

The three pictures draw the same data three ways.

**`weights_matmul.png`** — the stack as a chain of matrix multiplications.
The stack runs **right to left**, so op0 is the rightmost block and the last
op the leftmost.  Each block is flattened to look like a product:

```
 term names │ term values │  Σ  │ weights
 (rotated)  │ (one column │ sum │ (one chan_in x chan_out
             │  per chan)  │     │  matrix per term)
```

The term names are turned on their side in a narrow gutter, so the block
itself stays a picture.  Between the value layer and the weight layer is a
vertical strip with the summation arrow: that is where the terms are added
up.  Each term contributes one little `chan_in x chan_out` matrix of
weights, with every cell carrying its value.  The **constant `1`** is the
last row of every block, below the vocabulary terms — it is the affine's
offset (its value, written out) weighted by the affine's scale (its weight
cells), and it joins the sum like any other term.

**`weights_flow.png`** — the stack as a **left-to-right pipeline**, in
execution order: op0 first, the read-out last.  Each op is a slab drawn in
depth: the terms stack up behind the channel plane, faded the further back
they sit, so the figure reads as a pipeline rather than a table.  The same
constant `1` rides at the bottom of every slab.

Both share one colour bar (centred on zero) so the cells are comparable
across the whole figure, and both average out a spatial mux's extra axes.

**`weights_projection.png`** — the whole stack as **one table**: the
vocabulary's terms run down the page, the stack's layers run across it, and
each cell is that pair's channel matrix drawn as a matrix (inputs across,
outputs down).  For the `qg_apriori_wide` shape that is 5 rows × 7 columns,
35 cells of 2×2.

The constant `1` is a row of its own at the bottom, and — like the five
operators — it is **named in the left-hand gutter**, in the same box and at
the same size, so it reads as one more term of the sum rather than as a
footnote.  Because the constant has no input channel, its row is a row of
values rather than a matrix: each cell holds the **affine's scale** for that
layer (one number per out-channel), and the **affine's shift** is written out
underneath, one number per channel, because every channel shifts by its own
amount.

The constant's weight and value are per **layer**, not per term — each op
carries its own affine — so the constant row runs across the layers exactly
like the term rows do.

The figures are written **without** `bbox_inches="tight"`: each one lays
itself out, so two runs come out with identical spacing.  The colour bar
has its own strip at the right rather than being squeezed out of the table.

A spatial mux's weight varies from place to place, and a cell can only hold
one number for it, so a spatial cell is the **mean over the spatial field** —
and the figure says so underneath, because a mean is not the weight at any
one place.


### Config keys that pick the model's shape

```yaml
chan: 2            # the hidden width -- the stack carries this many channels
readout: ternary   # the read-out's mux type (also: spatial)
param: v4          # the op's parameter set, which carries the mux: v3 ternary
                   # (default) or v4 ternary over space
```

`param: v4` is what makes the op's weights a *field* -- one value per
(term, channel, pixel) instead of one per (term, channel) -- so the matrix
becomes `(n_terms, chan, chan, *spatial)`.

Every mux keeps exactly **one** weight matrix, named `weights`.  The mux
types that used to carry a separate logit matrix (`SoftmaxMux`, `SigmoidMux`,
`TernaryMuxV3`) are parked in `space/param/mux_old.py` and are not selected
from the config; if a probability is wanted again it is derived from
`self.weights`.

## Implementation Summary

This implementation provides:

1. **Lightning Fabric** for device/precision management (minimal overhead, DDP-ready)
2. **RunManager** for git-tracked experiment directories with:
   - Timestamp + git hash directory naming
   - Config YAML + app-directory SHA256
   - Git metadata (commit, branch, diff, dirty status) + readable `git_diff.patch`
   - CSV/TensorBoard metric logging
   - Artifact manifest with SHA256 hashes
   - Context-manager patching of `plt.savefig`, logging metrics, stdout/stderr
3. **FabricDeviceManager** for:
   - Correct device placement
   - Buffer registration
   - Precision-aware backward/clipping
   - Checkpoint save/load
4. **Deterministic algorithms** support via config
5. **Integration** into existing custom training loop (MCTS + gradient descent)

See `docs/superpowers/specs/2026-11-27-repro-gpu-design.md` for architecture details.
