"""Intermediate representation (IR) of a crochet pattern.

The text parser produces this IR, and an LLM can also emit it directly as
JSON (see docs/PATTERN_FORMAT.md).  Every operation works on a queue of
"parent" stitches: the stitches of the previous row that are still waiting
to be worked into.

Operations
----------
Work(stitch, consume, make)   make `make` stitches, all worked into the next
                              `consume` parents (sc = 1/1, inc = 1/2, dec = 2/1)
Chain(n)                      n chain stitches (no parents)
Skip(n)                       skip n parents
Ring(stitch, n)               magic ring with n stitches worked into it
Color(color)                  change colour from here on
Repeat(ops, times)            repeat ops `times` times; times=None means
                              "until the end of the row" (around / across)
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional, Union

from .notation import BASIC_STITCHES, COMPOUND


@dataclass
class Work:
    stitch: str = "sc"
    consume: int = 1
    make: int = 1
    loop: Optional[str] = None  # None|"both"|"flo"|"blo"
    same: bool = False  # into the same parent(s) as the previous stitch
    space: bool = False  # into a chain space
    fill: bool = False  # repeat until the row is used up ("sc around")
    reserve: int = 0  # with fill: leave this many parents ("to last 2 st")


@dataclass
class Chain:
    n: int = 1
    counts_as: Optional[str] = None  # "ch 3 (counts as dc)"


@dataclass
class Skip:
    n: int = 1


@dataclass
class Ring:
    stitch: str = "sc"
    n: int = 6


@dataclass
class Color:
    color: str = ""


@dataclass
class Repeat:
    ops: list = field(default_factory=list)
    times: Optional[int] = 1  # None = fill the rest of the row
    reserve: int = 0


Op = Union[Work, Chain, Skip, Ring, Color, Repeat]


@dataclass
class Row:
    ops: list = field(default_factory=list)
    label: str = ""
    expected: Optional[int] = None
    turn: bool = False
    join: bool = False
    loop: Optional[str] = None  # applies to every stitch of the row
    color: Optional[str] = None  # colour at the start of the row
    line: int = 0
    source: str = ""


@dataclass
class Part:
    name: str = "part"
    rows: list = field(default_factory=list)
    mode: Optional[str] = None  # "round" | "row" | None (infer)
    stuffed: Optional[bool] = None
    close: Optional[bool] = None
    copies: int = 1
    position: Optional[tuple] = None  # (x, y, z) in stitch widths
    rotation: Optional[tuple] = None  # (rx, ry, rz) degrees, applied x->y->z
    color: Optional[str] = None


@dataclass
class Pattern:
    name: str = "pattern"
    colors: dict = field(default_factory=dict)
    parts: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------- JSON ----

def op_to_dict(op) -> dict:
    if isinstance(op, Work):
        d = {"op": "work", "stitch": op.stitch, "consume": op.consume, "make": op.make}
        for k in ("loop", "same", "space", "fill", "reserve"):
            v = getattr(op, k)
            if v:
                d[k] = v
        return d
    if isinstance(op, Chain):
        d = {"op": "chain", "n": op.n}
        if op.counts_as:
            d["counts_as"] = op.counts_as
        return d
    if isinstance(op, Skip):
        return {"op": "skip", "n": op.n}
    if isinstance(op, Ring):
        return {"op": "ring", "stitch": op.stitch, "n": op.n}
    if isinstance(op, Color):
        return {"op": "color", "color": op.color}
    if isinstance(op, Repeat):
        d = {"op": "repeat", "times": "fill" if op.times is None else op.times,
             "ops": [op_to_dict(o) for o in op.ops]}
        if op.reserve:
            d["reserve"] = op.reserve
        return d
    raise TypeError(op)


def op_from_obj(obj) -> list:
    """Accept a dict op, or a shorthand string such as "sc", "inc", "2 sc in next st"."""
    if isinstance(obj, str):
        from .parser import parse_instructions  # local import (cycle)
        return parse_instructions(obj)
    if not isinstance(obj, dict):
        raise ValueError(f"invalid op: {obj!r}")
    kind = obj.get("op")
    if kind is None:
        # shorthand {"sc": 6} / {"inc": 6} / {"chain": 10}
        if len(obj) == 1:
            (k, v), = obj.items()
            k = k.lower()
            if k in ("ch", "chain"):
                return [Chain(int(v))]
            if k in BASIC_STITCHES or k in COMPOUND:
                base, consume, make = COMPOUND.get(k, (k, 1, 1))
                if v in ("fill", "around", "across", None):
                    return [Work(base, consume, make, fill=True)]
                return [Repeat([Work(base, consume, make)], int(v))]
        raise ValueError(f"op without 'op' field: {obj!r}")
    if kind == "work":
        stitch = obj.get("stitch", "sc")
        consume, make = obj.get("consume"), obj.get("make")
        if stitch in COMPOUND:
            stitch, c2, m2 = COMPOUND[stitch]
            consume = c2 if consume is None else consume
            make = m2 if make is None else make
        return [Work(stitch, int(1 if consume is None else consume), int(1 if make is None else make),
                     loop=obj.get("loop"), same=bool(obj.get("same", False)),
                     space=bool(obj.get("space", False)), fill=bool(obj.get("fill", False)),
                     reserve=int(obj.get("reserve", 0)))]
    if kind == "chain":
        return [Chain(int(obj.get("n", 1)), obj.get("counts_as"))]
    if kind == "skip":
        return [Skip(int(obj.get("n", 1)))]
    if kind == "ring":
        return [Ring(obj.get("stitch", "sc"), int(obj.get("n", 6)))]
    if kind == "color":
        return [Color(str(obj.get("color", "")))]
    if kind == "repeat":
        times = obj.get("times", 1)
        ops = []
        for o in obj.get("ops", []):
            ops.extend(op_from_obj(o))
        return [Repeat(ops, None if times in ("fill", "around", "across", None) else int(times),
                       int(obj.get("reserve", 0)))]
    raise ValueError(f"unknown op type {kind!r}")


def pattern_to_dict(p: Pattern) -> dict:
    parts = []
    for part in p.parts:
        pd = {"name": part.name, "rows": []}
        for k in ("mode", "stuffed", "close", "position", "rotation", "color"):
            v = getattr(part, k)
            if v is not None:
                pd[k] = list(v) if isinstance(v, tuple) else v
        if part.copies != 1:
            pd["copies"] = part.copies
        for row in part.rows:
            rd = {"label": row.label, "ops": [op_to_dict(o) for o in row.ops]}
            for k in ("expected", "loop", "color"):
                v = getattr(row, k)
                if v is not None:
                    rd[k] = v
            if row.turn:
                rd["turn"] = True
            if row.join:
                rd["join"] = True
            pd["rows"].append(rd)
        parts.append(pd)
    out = {"name": p.name, "colors": dict(p.colors), "parts": parts}
    if p.notes:
        out["notes"] = list(p.notes)
    return out


def pattern_from_dict(d: dict) -> Pattern:
    pat = Pattern(name=d.get("name", "pattern"), colors=dict(d.get("colors", {})),
                  notes=list(d.get("notes", [])))
    parts = d.get("parts")
    if parts is None and "rows" in d:  # single-part shorthand
        parts = [{"name": d.get("name", "part"), "rows": d["rows"],
                  **{k: d[k] for k in ("mode", "stuffed", "close") if k in d}}]
    for i, pd in enumerate(parts or []):
        part = Part(name=pd.get("name", f"part{i + 1}"), mode=pd.get("mode"),
                    stuffed=pd.get("stuffed"), close=pd.get("close"),
                    copies=int(pd.get("copies", 1)), color=pd.get("color"))
        if pd.get("position") is not None:
            part.position = tuple(float(x) for x in pd["position"])
        if pd.get("rotation") is not None:
            part.rotation = tuple(float(x) for x in pd["rotation"])
        for j, rd in enumerate(pd.get("rows", [])):
            if isinstance(rd, str):
                from .parser import parse_row_text
                part.rows.extend(parse_row_text(rd, f"R{j + 1}"))
                continue
            ops = []
            raw = rd.get("ops", [])
            if isinstance(raw, str):
                raw = [raw]
            for o in raw:
                ops.extend(op_from_obj(o))
            part.rows.append(Row(ops=ops, label=str(rd.get("label", f"R{j + 1}")),
                                 expected=rd.get("expected"), turn=bool(rd.get("turn", False)),
                                 join=bool(rd.get("join", False)), loop=rd.get("loop"),
                                 color=rd.get("color"), source=str(rd.get("source", ""))))
        pat.parts.append(part)
    return pat


def to_jsonable(obj):
    return asdict(obj)
