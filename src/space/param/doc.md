# Mux / operator / read-out shape conventions

The layout rule is that **the term axis trails**. The terms a mux mixes
arrive with the term axis last (`working_set` is `(B, C, *spatial, n)`), so
the weight matrix keeps its term axis last too. Nothing has to be permuted
between the terms and the matrix: one `einsum` covers every case.

## Per-op mux matrix

```
W : (C_out, C_in, n_terms)              non-spatial
W : (C_out, C_in, n_terms, *spatial)    spatial
```

* `C_out` first, `C_in` second — the way a linear layer's weight reads
  (outputs down, inputs across).
* `n_terms` last — it matches the trailing term axis of `working_set`.

The contraction is a single einsum, no permutes:

```
out[b, c_out, *spatial] = sum_t sum_k W[c_out, k, t] * term[b, k, *spatial, t]
```

einsum letters: `o` = out-channel, `k` = in-channel, `t` = term,
`L` = leading (batch/depth) axes, `S` = spatial axes.

For `C_out == C_in == 1` this is the scalar `sum_t W[t] * term[t]` — no
special case, the same contraction with a `(1, 1, n)` matrix.

## Stacked ops tensor (the whole stack)

When the ops are gathered for a figure or a checkpoint they stack on a new
leading axis:

```
ops : (n_ops, C_out, C_in, n_terms)     == "L C_out C_in", terms trailing
```

`L` is the layer (op) axis. A spatial mux averages its spatial axes away
at collection time (the figures show one number per cell).

## Read-out

The read-out is just a linear over the stack's channels — no term axis:

```
W_readout : (C_out, C_in)               non-spatial
W_readout : (C_out, C_in, *spatial)     spatial

out[b, c_out, *spatial] = sum_k W[c_out, k] * stack[b, k, *spatial]
```

Storage is `(C_out, C_in)` so the forward is `W @ x` (out-first, same as
every other matrix). The old code kept `(chan, chan_out)` and a hand-built
einsum; that is gone.

## Reporting

A mux's `MuxReport.weights` keeps the term axis first **for reporting
only**: `select_channels` picks the live terms, so it wants `(n_terms, ...)`.
The mux transposes its parameter `(C_out, C_in, n_terms)` →
`(n_terms, C_out, C_in)` exactly once, in `channel_report`, at the boundary.
Everything downstream of the report (render, panels) reads term-first, so
it is unchanged. This is the single permitted permute, and it lives at the
edge between "how the weight is stored/used" and "how it is reported".

# Code style

Prefer clear, concise, modular code (DRY). Extract repeated lines that express a
shared template or architecture into a reusable module, class, or small primitive
with one obvious place to edit. Modularity is a robustness and maintenance
requirement, not just a line-count target. Keep comments sparse: document shapes
and non-obvious invariants, not syntax, nearby code, or design history. Put the
latter in documentation when it is useful for future reference.

For plots, `space.plot.layout` owns reusable figure/cell construction, inch-based
coordinates, tiles, scales, and color bars. Figure modules supply data, geometry,
and labels; `cells` and `style` provide lower-level drawing primitives.
