"""Build a stitch graph from the IR.

Every stitch becomes a node.  A node knows which stitches of the previous
row it was worked into (its *parents*) and the row it belongs to; the
order of the nodes inside a row is the working order.  This topology is
all the physics solver needs to recover the 3D shape.

The builder also checks the pattern: running out of stitches, stitches left
unworked at the end of a round, and stated stitch counts that do not match
what the instructions actually produce.  These diagnostics are useful as a
"does this pattern even make sense" signal for generated patterns.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from .ir import Chain, Color, Part, Pattern, Repeat, Ring, Row, Skip, Work
from .notation import DEFAULT_COLOR, resolve_color, spec


@dataclass
class Node:
    id: int
    kind: str
    part: int
    row: int
    parents: list
    loop: str = "both"
    color: str = DEFAULT_COLOR

    @property
    def height(self) -> float:
        return spec(self.kind).height

    @property
    def width(self) -> float:
        return spec(self.kind).width


@dataclass
class PartGraph:
    index: int
    name: str
    mode: str  # "round" | "row"
    foundation: str  # "ring" | "chain" | "chain_ring" | "oval"
    rows: list = field(default_factory=list)  # list[list[node id]]
    labels: list = field(default_factory=list)
    closed: list = field(default_factory=list)  # row forms a closed loop
    anchor: Optional[int] = None
    closer: Optional[int] = None
    stuffed: bool = False
    position: Optional[tuple] = None
    rotation: Optional[tuple] = None
    expected: list = field(default_factory=list)

    @property
    def stitch_count(self) -> int:
        return sum(len(r) for r in self.rows)


@dataclass
class Diagnostic:
    level: str  # "error" | "warning" | "info"
    part: str
    row: str
    message: str

    def __str__(self) -> str:
        where = f"{self.part}" + (f" / {self.row}" if self.row else "")
        return f"{self.level.upper()}: {where}: {self.message}"


@dataclass
class StitchGraph:
    nodes: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)

    @property
    def errors(self) -> list:
        return [d for d in self.diagnostics if d.level == "error"]

    @property
    def warnings(self) -> list:
        return [d for d in self.diagnostics if d.level == "warning"]

    def summary(self) -> dict:
        return {
            "parts": [{"name": p.name, "mode": p.mode, "foundation": p.foundation,
                       "rows": len(p.rows), "stitches": sum(len(r) for r in p.rows),
                       "row_counts": [len(r) for r in p.rows], "stuffed": p.stuffed,
                       "closed_end": p.closer is not None} for p in self.parts],
            "total_stitches": sum(1 for n in self.nodes if n.kind not in ("ring", "close")),
            "errors": [str(d) for d in self.errors],
            "warnings": [str(d) for d in self.warnings],
        }


def _infer_mode(part: Part) -> str:
    if part.mode in ("round", "row"):
        return part.mode
    rows = part.rows
    if not rows:
        return "round"

    def has_ring(ops):
        for o in ops:
            if isinstance(o, Ring):
                return True
            if isinstance(o, Repeat) and has_ring(o.ops):
                return True
        return False

    if has_ring(rows[0].ops):
        return "round"
    row_labels = sum(1 for r in rows if r.label.lower().startswith("row"))
    rnd_labels = sum(1 for r in rows if r.label.lower().startswith("rnd"))
    if row_labels > rnd_labels:
        return "row"
    if rnd_labels > row_labels:
        return "round"
    if any(r.turn for r in rows[:3]) and not any(r.join for r in rows[:1]):
        return "row"
    return "round"


class _PartBuilder:
    def __init__(self, g: StitchGraph, part: Part, pidx: int, palette: dict):
        self.g = g
        self.part = part
        self.palette = palette
        self.mode = _infer_mode(part)
        self.pg = PartGraph(index=pidx, name=part.name, mode=self.mode, foundation="ring",
                            position=part.position, rotation=part.rotation)
        self.queue: deque = deque()
        self.cur: list = []
        self.last_parents: list = []
        if part.color:
            self.color = resolve_color(part.color, palette)
        elif palette:  # default to the first colour the pattern defines
            self.color = resolve_color(next(iter(palette)), palette)
        else:
            self.color = None
        self.row_label = ""
        self.row_loop: Optional[str] = None
        self.row_index = 0
        self.first_worked = True
        self.unworked_ok = False

    # -- helpers ---------------------------------------------------------
    def diag(self, level: str, msg: str):
        self.g.diagnostics.append(Diagnostic(level, self.part.name, self.row_label, msg))

    def new_node(self, kind: str, parents: list, loop: Optional[str] = None) -> int:
        nid = len(self.g.nodes)
        self.g.nodes.append(Node(nid, kind, self.pg.index, self.row_index, list(parents),
                                 loop or "both", self.color or resolve_color(None)))
        return nid

    def ensure_anchor(self) -> int:
        if self.pg.anchor is None:
            nid = len(self.g.nodes)
            self.g.nodes.append(Node(nid, "ring", self.pg.index, -1, [], "both",
                                     self.color or resolve_color(None)))
            self.pg.anchor = nid
            self.pg.foundation = "ring"
        return self.pg.anchor

    def take(self, n: int) -> list:
        if n <= 0:
            return list(self.last_parents)
        if len(self.queue) >= n:
            return [self.queue.popleft() for _ in range(n)]
        if self.first_worked and not self.queue and not self.pg.rows:
            # stitches worked "into the ring" without an explicit magic ring
            return [self.ensure_anchor()]
        if self.pg.anchor is not None and not self.pg.rows and not self.queue:
            return [self.pg.anchor]
        got = [self.queue.popleft() for _ in range(len(self.queue))]
        self.diag("error", f"ran out of stitches: needed {n - len(got)} more to work into")
        return got or list(self.last_parents) or ([self.cur[-1]] if self.cur else [self.ensure_anchor()])

    # -- op execution -----------------------------------------------------
    def run_ops(self, ops: list):
        for op in ops:
            self.run_op(op)

    def run_op(self, op):
        if isinstance(op, Color):
            self.color = resolve_color(op.color, self.palette)
        elif isinstance(op, Chain):
            if op.counts_as:
                self.work(Work(op.counts_as, 1, 1))
            else:
                for _ in range(op.n):
                    nid = self.new_node("ch", [])
                    self.cur.append(nid)
        elif isinstance(op, Skip):
            if len(self.queue) < op.n:
                self.diag("error", f"cannot skip {op.n}: only {len(self.queue)} stitches left")
            for _ in range(min(op.n, len(self.queue))):
                self.queue.popleft()
        elif isinstance(op, Ring):
            self.ring(op)
        elif isinstance(op, Work):
            if op.fill:
                guard = 0
                single = copy.copy(op)
                single.fill = False
                while len(self.queue) > op.reserve and guard < 5000:
                    self.work(single)
                    guard += 1
                if guard == 0 and not op.same and not op.reserve:
                    self.diag("warning", f"'{op.stitch} around/across' had no stitches to work into")
            else:
                self.work(op)
        elif isinstance(op, Repeat):
            if op.times is None:
                guard = 0
                while len(self.queue) > op.reserve and guard < 5000:
                    before = len(self.queue)
                    self.run_ops(op.ops)
                    guard += 1
                    if len(self.queue) >= before:
                        break
                if guard == 0:
                    self.diag("warning", "repeat 'around/across' had no stitches to work into")
            else:
                for _ in range(max(0, op.times)):
                    self.run_ops(op.ops)

    def ring(self, op: Ring):
        # "12 dc in ring" after a chain ring: work into the chain loop
        if self.queue and all(self.g.nodes[q].kind == "ch" for q in self.queue) and self.pg.foundation == "chain_ring":
            parents = list(self.queue)
            self.queue.clear()
            n = max(op.n, 1)
            for k in range(n):
                p = parents[min(len(parents) - 1, k * len(parents) // n)]
                self.cur.append(self.new_node(op.stitch, [p], self.row_loop))
            self.last_parents = [parents[-1]]
            return
        a = self.ensure_anchor()
        for _ in range(op.n):
            self.cur.append(self.new_node(op.stitch, [a], self.row_loop))
        self.last_parents = [a]

    def work(self, op: Work):
        if op.same:
            parents = list(self.last_parents) if self.last_parents else self.take(1)
        elif op.space:
            # a chain space: all consecutive chain stitches at the front of the queue
            parents = []
            while self.queue and self.g.nodes[self.queue[0]].kind == "ch":
                parents.append(self.queue.popleft())
            if not parents:
                parents = self.take(max(op.consume, 1))
        else:
            parents = self.take(op.consume)
        loop = op.loop or self.row_loop
        for _ in range(op.make):
            self.cur.append(self.new_node(op.stitch, parents, loop))
        self.last_parents = parents

    # -- rows ----------------------------------------------------------------
    def _run_row(self, ops: list):
        self.cur = []
        self.last_parents = []
        self.run_ops(ops)

    def _produced(self) -> int:
        return sum(1 for n in self.cur if self.g.nodes[n].kind != "ch")

    def _rollback(self, snap):
        n_nodes, queue, color, n_diag = snap
        del self.g.nodes[n_nodes:]
        del self.g.diagnostics[n_diag:]
        self.queue = deque(queue)
        self.color = color
        if self.pg.anchor is not None and self.pg.anchor >= n_nodes:
            self.pg.anchor = None
        self.cur = []
        self.last_parents = []

    def build(self) -> PartGraph:
        rows = list(self.part.rows)
        for ri, row in enumerate(rows):
            self.row_label = row.label or f"row {ri + 1}"
            self.row_loop = row.loop
            if row.color:
                self.color = resolve_color(row.color, self.palette)
            ops = list(row.ops)

            # foundation chain
            if not self.pg.rows and ops and isinstance(ops[0], Chain) and not ops[0].counts_as and self.pg.anchor is None:
                ch = ops.pop(0)
                self.row_index = 0
                chain = [self.new_node("ch", []) for _ in range(ch.n)]
                self.pg.rows.append(chain)
                self.pg.labels.append("foundation chain")
                self.pg.closed.append(False)
                self.pg.expected.append(None)
                rest_is_join = row.join and not any(isinstance(o, (Work, Repeat)) for o in ops)
                if self.mode == "row":
                    self.pg.foundation = "chain"
                    self.queue = deque(reversed(chain))
                elif rest_is_join or (row.join and len(ops) == 0):
                    self.pg.foundation = "chain_ring"
                    self.pg.closed[-1] = True
                    self.queue = deque(chain)
                else:
                    self.pg.foundation = "oval"
                    self.queue = deque(list(reversed(chain)) + chain[1:-1])
                if rest_is_join:
                    ops = [o for o in ops if not isinstance(o, Chain)]
                if not ops:
                    continue

            alt_ops = None
            if self.pg.rows:
                # turning / starting chains: "ch 1" never counts as a stitch, "ch 3" at the start
                # of a dc row usually does.  Both readings are tried against the stated count.
                if ops and isinstance(ops[0], Chain) and ops[0].counts_as is None and ops[0].n >= 2 \
                        and len(ops) > 1:
                    lead = ops[0]
                    rest = ops[1:]
                    if rest and isinstance(rest[0], Chain) is False:
                        kind = _dominant_stitch(rest) or {2: "hdc", 3: "dc", 4: "tr"}.get(lead.n, "dtr")
                        counted = [Work(kind, 1, 1)] + rest
                        if lead.n >= 3:
                            ops, alt_ops = counted, rest
                        else:
                            ops, alt_ops = rest, counted
                while ops and isinstance(ops[0], Chain) and not (ops[0].counts_as and ops[0].counts_as != "none"):
                    ops.pop(0)
                if row.turn:
                    tail_colors = []
                    while ops and isinstance(ops[-1], (Chain, Color)):
                        o = ops.pop()
                        if isinstance(o, Color):
                            tail_colors.insert(0, o)
                    ops.extend(tail_colors)
                if not ops or all(isinstance(o, Color) for o in ops):
                    for o in ops:
                        self.run_op(o)
                    if row.turn and self.mode == "round" and self.pg.rows:
                        self.queue = deque(reversed(list(self.queue)))
                    continue

            self.row_index = len(self.pg.rows)
            snap = (len(self.g.nodes), deque(self.queue), self.color, len(self.g.diagnostics))
            self._run_row(ops)
            if row.expected is not None and self._produced() != row.expected:
                # Ambiguous shorthand: try other readings and keep one that matches the
                # stated count.  e.g. "ch 3" counting as a stitch or not, and
                # "sc, inc around" meaning "(sc, inc) around".
                candidates = []
                if alt_ops is not None:
                    candidates.append(alt_ops)
                for base in [ops] + ([alt_ops] if alt_ops is not None else []):
                    if len(base) > 1 and not any(isinstance(o, Ring) for o in base):
                        body = [copy.copy(o) for o in base if not isinstance(o, Color)]
                        for o in body:
                            if isinstance(o, Work):
                                o.fill = False
                        if any(isinstance(o, (Work, Repeat)) for o in body):
                            candidates.append([Repeat(body, None)])
                matched = False
                for cand in candidates:
                    self._rollback(snap)
                    self._run_row(cand)
                    if self._produced() == row.expected:
                        matched = True
                        break
                if not matched:
                    self._rollback(snap)
                    self._run_row(ops)
            self.first_worked = False
            if not self.cur:
                self.diag("warning", "row produced no stitches")
                continue
            unworked = len(self.queue)
            stitches = [n for n in self.cur if self.g.nodes[n].kind != "ch"]
            produced = len(stitches)
            if row.expected is not None and row.expected not in (produced, len(self.cur)):
                self.diag("error", f"stated count is {row.expected} but the instructions make {produced}")
            if unworked and self.mode == "round" and self.pg.rows:
                self.diag("warning", f"{unworked} stitch(es) of the previous round left unworked")
            closed = self.mode == "round" and unworked == 0 and len(self.cur) >= 3
            self.pg.rows.append(list(self.cur))
            self.pg.labels.append(self.row_label)
            self.pg.closed.append(closed)
            self.pg.expected.append(row.expected)
            if self.mode == "row" or row.turn:
                self.queue = deque(reversed(self.cur))
            else:
                self.queue = deque(self.cur)

        # gather the last round closed?
        pg = self.pg
        if pg.rows and pg.mode == "round" and pg.closed[-1]:
            last = pg.rows[-1]
            want = self.part.close if self.part.close is not None else (
                len(last) <= 8 and len(pg.rows) > 2 and pg.foundation in ("ring", "oval"))
            if want:
                nid = len(self.g.nodes)
                self.g.nodes.append(Node(nid, "close", pg.index, len(pg.rows), list(last), "both",
                                         self.g.nodes[last[-1]].color))
                pg.closer = nid
        if self.part.stuffed is not None:
            pg.stuffed = bool(self.part.stuffed)
        else:
            pg.stuffed = pg.mode == "round" and pg.closer is not None and pg.foundation in ("ring", "oval")
        if pg.anchor is not None and pg.rows:
            first = pg.rows[0] if pg.foundation == "ring" else pg.rows[0]
            if first:
                self.g.nodes[pg.anchor].color = self.g.nodes[first[0]].color
        return pg


def _dominant_stitch(ops: list) -> Optional[str]:
    counts: dict = {}

    def walk(o):
        if isinstance(o, Work):
            counts[o.stitch] = counts.get(o.stitch, 0) + 1
        elif isinstance(o, Repeat):
            for x in o.ops:
                walk(x)
        elif isinstance(o, Ring):
            counts[o.stitch] = counts.get(o.stitch, 0) + 1

    for o in ops:
        walk(o)
    return max(counts, key=counts.get) if counts else None


def build_graph(pattern: Pattern) -> StitchGraph:
    g = StitchGraph()
    palette = {k.lower(): v for k, v in pattern.colors.items()}
    for part in pattern.parts:
        for c in range(max(1, part.copies)):
            p = copy.copy(part)
            if part.copies > 1:
                p.name = f"{part.name} #{c + 1}"
            before = len(g.diagnostics)
            pg = _PartBuilder(g, p, len(g.parts), palette).build()
            if c > 0:  # report diagnostics once per part
                del g.diagnostics[before:]
            if pg.rows:
                g.parts.append(pg)
    for w in pattern.warnings:
        g.diagnostics.append(Diagnostic("warning", "parser", "", w))
    if not g.parts:
        g.diagnostics.append(Diagnostic("error", "pattern", "", "no stitches found in pattern"))
    return g
