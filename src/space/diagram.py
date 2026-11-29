"""Terminal diagram of the stack."""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple
import torch

__all__ = ["Diagram", "render_diagram", "OP_COLOR", "TERM_COLOR"]

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

OP_COLOR = "\033[38;5;39m"
TERM_COLOR = "\033[38;5;41m"
FG = "\033[38;5;255m"


@dataclass
class OpNode:
    index: int
    token: str
    arity: int
    weight: float
    skip: float
    # (name, mean, std) per channel -- std is 0 for a 1D mux, and the spread
    # of the field for a spatial one
    channels: List[Tuple[str, float, float]] = field(default_factory=list)
    # the channel pairs of the mux's matrix: (in, out) for every column.
    # empty when the mux is a single channel (nothing to pair)
    channel_pairs: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class Diagram:
    nodes: List[OpNode]
    capacity: int

    @staticmethod
    def from_reports(
        reports,
        arities: Sequence[int],
        name_fn: Callable[[int], str],
        capacity: int,
    ) -> "Diagram":
        nodes = []
        for r in reports:
            op = r.final  # every report of the op, combined
            if op.size == 0:
                nodes.append(OpNode(index=r.index, token=".", arity=0, weight=0.0, skip=r.skip))
                continue

            # a mux's weight is a matrix -- terms x (out, in) channels, plus
            # the spatial axes for a spatial mux.  Each (out, in) column is
            # a channel pair, and the terminal shows one row per pair so
            # the matrix's structure survives.
            w = op.weights.detach().to(torch.float32)
            chan_out = w.shape[1] if w.dim() > 2 else 1
            chan_in = w.shape[2] if w.dim() > 2 else 1
            # (K, chan_out, chan_in, *spatial) -> (K, pairs, *spatial): the
            # channel axes fold together and the spatial axes stay put
            w = w.reshape(w.shape[0], chan_out * chan_in, *w.shape[3:])
            n_pairs = w.shape[1]
            if w.dim() > 2:
                # a spatial mux: each (term, pair) carries a field, and the
                # terminal shows that field's mean and spread
                spatial_axes = tuple(range(2, w.dim()))
                means = w.mean(dim=spatial_axes).cpu().tolist()      # (K, pairs)
                stds = w.std(dim=spatial_axes, unbiased=False).cpu().tolist()
            else:
                means = w.cpu().tolist()                  # (K, pairs)
                stds = [[0.0] * n_pairs for _ in range(w.shape[0])]

            # the rows of the table: one per (term, channel pair)
            channels = []
            for row_i, tok in enumerate(op.ids):
                term = name_fn(int(tok))
                for pair_i in range(n_pairs):
                    c_out = pair_i // chan_in
                    c_in = pair_i % chan_in
                    label = f"{term}[{c_in}->{c_out}]" if n_pairs > 1 else term
                    channels.append((label, means[row_i][pair_i], stds[row_i][pair_i]))

            # the op's own token is the term with the largest weight
            best_row = max(range(len(means)), key=lambda i: max(abs(v) for v in means[i]))
            tok = op.ids[best_row]
            best_pair = max(range(n_pairs), key=lambda p: abs(means[best_row][p]))

            # two rows that are not tokens, added after the best channel is
            # picked so they can never be mistaken for one of the op's terms:
            #   "1"     the constant the op adds on top of the weighted mix
            #           (the affine's shift; 0 when there is none)
            #   "skip"  how much of the previous value the gate passes through
            offset = 0.0 if op.offset is None else float(torch.as_tensor(op.offset).float().mean())
            channels.append(("1", offset, 0.0))
            # channels.append(("skip", r.skip, 0.0))

            nodes.append(
                OpNode(
                    index=r.index,
                    token=name_fn(int(tok)),
                    arity=arities[tok] if tok < len(arities) else 1,
                    weight=abs(means[best_row][best_pair]),
                    skip=r.skip,
                    channels=channels,
                    channel_pairs=[(p // chan_in, p % chan_in) for p in range(n_pairs)],
                )
            )
        return Diagram(nodes=nodes, capacity=capacity)

    def rpn(self) -> List[str]:
        return [n.token for n in self.nodes if n.token != "."]

    def reverse_equation(self) -> str:
        return " ".join(self.rpn())


def render_diagram(diag: Diagram, width: int = 14, threshold: float = 0.05, color: bool = True) -> str:
    # Gather all unique variable/token names across all steps in order of appearance
    var_names = []
    seen = set()
    for node in diag.nodes:
        if node.token == ".":
            continue
        # the op's own token is only a row of its own when the channel
        # labels do not already carry it (they do once the mux is a matrix)
        if not any(tok.startswith(node.token + "[") for tok, _, _ in node.channels):
            if node.token not in seen:
                seen.add(node.token)
                var_names.append(node.token)
        for tok, _, _ in node.channels:
            if tok not in seen:
                seen.add(tok)
                var_names.append(tok)

    n_steps = len([n for n in diag.nodes if n.token != "."])

    # Map each (step_idx, var_name) -> (mean, std)
    grid = {}
    step_col = 0
    for node in diag.nodes:
        if node.token == ".":
            continue
        for tok, mean, std in node.channels:
            grid[(tok, step_col)] = (mean, std)
        step_col += 1

    # a spatial channel is summarised as mean +- std; a 1D one is just a value
    def _cell(mean, std):
        if std > 0:
            return f"{mean:+.3f}±{std:.2f}"
        return f"{mean:+.3f}"

    rows = []
    for var in var_names:
        cells = []
        for s in range(n_steps):
            v = grid.get((var, s))
            cells.append("" if v is None else _cell(v[0], v[1]))
        rows.append((var, cells))

    col_w = max([len(c) for _, cells in rows for c in cells] + [len("var")]) + 2

    lines = [
        BOLD + FG + "stack program" + RESET,
        f"   {'var':<6} " + "".join(f"{s:<{col_w}}" for s in range(n_steps)),
    ]

    for var, cells in rows:
        lines.append(f"   {var:<6} " + "".join(f"{c:<{col_w}}" for c in cells))

    lines.append("")
    lines.append(BOLD + FG + "equation (RPN)" + RESET)
    eq_str = diag.reverse_equation()
    lines.append(f"   {eq_str}")

    text = "\n".join(lines)
    if color:
        return text

    out, i = [], 0
    while i < len(text):
        if text[i] == "\033":
            j = text.find("m", i)
            i = len(text) if j < 0 else j + 1
            continue
        out.append(text[i])
        i += 1
    return "".join(out)