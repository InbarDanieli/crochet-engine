"""Synthetic training data: random valid patterns, rendered from random views.

Each sample is a pattern written in standard US notation (the same text an
LLM should learn to write) plus renders of the 3D model the engine builds from
it.  Patterns are generated from a handful of common shape families, checked
with the engine, and kept only if every stated stitch count is right.

Run it as a script::

    python -m crochet_engine.synth --n 1000 --views 4 --out data/synth

Output layout::

    out/
      patterns/000042.txt     the pattern text (training target)
      patterns/000042.json    the same pattern as JSON IR
      images/000042_0.png     renders (training inputs)
      masks/000042_0.png      silhouettes of the renders
      dataset.jsonl           one line per image, with paths, view and metadata
      stats.json              counts per shape family, failures, timing

Every sample is reproducible from ``--seed`` and its index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from PIL import Image

from .notation import COLOR_NAMES

# Colour names that read well in a pattern ("light blue" rather than "#9cc3e8").
_COLORS = sorted({n for n in COLOR_NAMES if n not in ("gray", "light gray", "dark gray", "navy blue")})
_LABELS = "ABCD"


@dataclass
class Sample:
    """One generated pattern, before rendering."""

    shape: str
    text: str
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------- helpers


def _inc(n: int, d: int) -> str:
    """Round going from n to n + d stitches with d evenly spaced increases."""
    k = n // d - 1
    if k == 0:
        return f"inc x{d}"
    return f"({'sc' if k == 1 else f'sc {k}'}, inc) x{d}"


def _dec(n: int, d: int) -> str:
    """Round going from n to n - d stitches with d evenly spaced decreases."""
    k = n // d - 2
    if k == 0:
        return f"dec x{d}"
    return f"({'sc' if k == 1 else f'sc {k}'}, dec) x{d}"


class _Rounds:
    """Collects rounds and writes them out, merging runs of plain rounds."""

    def __init__(self, word: str = "Rnd"):
        self.word = word
        self.lines: list[str] = []
        self.n = 0  # rounds written so far
        self._plain: Optional[tuple[int, int, str, int]] = None  # (first, last, text, count)

    def _flush(self):
        if self._plain:
            a, b, text, count = self._plain
            label = f"{self.word} {a}" if a == b else f"{self.word}s {a}-{b}"
            self.lines.append(f"{label}: {text} ({count})")
            self._plain = None

    def add(self, text: str, count: int, tag: str = ""):
        self.n += 1
        self._flush()
        self.lines.append(f"{self.word} {self.n}{tag}: {text} ({count})")

    def plain(self, count: int, times: int = 1, text: str = "sc around"):
        for _ in range(times):
            self.n += 1
            if self._plain and self._plain[2] == text and self._plain[3] == count:
                self._plain = (self._plain[0], self.n, text, count)
            else:
                self._flush()
                self._plain = (self.n, self.n, text, count)

    def note(self, line: str):
        self._flush()
        self.lines.append(line)

    def done(self) -> list[str]:
        self._flush()
        return self.lines


def _palette(rng: random.Random, k: int) -> dict[str, str]:
    names = rng.sample(_COLORS, k)
    return {_LABELS[i]: names[i] for i in range(k)}


def _header(title: str, colors: dict[str, str]) -> list[str]:
    return [f"Title: {title}",
            "Colors: " + ", ".join(f"{k} = {v}" for k, v in colors.items()), ""]


def _text(title: str, colors: dict[str, str], lines: list[str]) -> str:
    """Pattern text; colours that are never used are left out of the header."""
    used = {"A"} | {ln[len("Change to "):-1] for ln in lines if ln.startswith("Change to ")}
    colors = {k: v for k, v in colors.items() if k in used}
    return "\n".join(_header(title, colors) + lines)


def _color_plan(rng: random.Random, n_rounds: int, colors: dict[str, str]) -> dict[int, str]:
    """Which round (1-based) switches to which colour label."""
    labels = list(colors)
    if len(labels) == 1 or n_rounds < 4:
        return {}
    style = rng.choice(["change", "stripes"])
    if style == "change":
        return {rng.randint(n_rounds // 3, max(n_rounds // 3, n_rounds - 2)): labels[1]}
    width = rng.randint(1, 3)
    plan, cur = {}, 0
    r = rng.randint(2, 4)
    while r <= n_rounds:
        cur = (cur + 1) % len(labels)
        plan[r] = labels[cur]
        r += width
    return plan


def _apply_colors(rounds: _Rounds, plan: dict[int, str]):
    """Return a callback that writes 'Change to X.' before the planned rounds."""
    def before(next_round: int):
        if next_round in plan:
            rounds.note(f"Change to {plan[next_round]}.")
    return before


# ---------------------------------------------------------- shape families


def gen_sphere(rng: random.Random) -> Sample:
    """Balls, eggs and capsules: increase, work even, decrease, stuff, close."""
    s = 6
    n_inc = rng.randint(3, 7)
    plateau = rng.randint(0, 10)
    egg = rng.random() < 0.4
    colors = _palette(rng, rng.choice([1, 1, 2, 2, 3]))
    # plan the rounds first so colour changes can be placed
    plan_ops: list[tuple[str, int]] = [("ring", s)]
    n = s
    for _ in range(n_inc):
        if egg and rng.random() < 0.4:
            plan_ops.append(("plain", n))
        plan_ops.append(("inc", n + s))
        n += s
    plan_ops += [("plain", n)] * plateau
    stuff_at = None
    while n > s:
        if egg and rng.random() < 0.25:
            plan_ops.append(("plain", n))
        if n - s <= 2 * s and stuff_at is None:
            stuff_at = len(plan_ops)
        plan_ops.append(("dec", n - s))
        n -= s
    cplan = _color_plan(rng, len(plan_ops), colors)
    R = _Rounds("Rnd")
    before = _apply_colors(R, cplan)
    prev = 0
    for i, (op, count) in enumerate(plan_ops):
        if i == stuff_at:
            R.note("Stuff.")
        before(i + 1)
        if op == "ring":
            R.add(f"{count} sc in magic ring", count)
        elif op == "inc":
            R.add(_inc(prev, count - prev), count)
        elif op == "dec":
            R.add(_dec(prev, prev - count), count)
        else:
            R.plain(count)
        prev = count
    R.note("Fasten off and close the hole.")
    shape = "egg" if egg else ("capsule" if plateau > n_inc + 2 else "ball")
    return Sample(shape, _text(shape.capitalize(), colors, R.done()),
                  {"increase_rounds": n_inc, "even_rounds": plateau})


def gen_tube(rng: random.Random) -> Sample:
    """Cups, tubes and hats: a base, straight walls, an open or flared top."""
    s = 6
    n_inc = rng.randint(2, 6)
    blo = rng.random() < 0.6  # BLO round gives a flat base and a sharp edge
    walls = rng.randint(3, 16)
    top = rng.choice(["open", "open", "flare", "narrow", "slst"])
    colors = _palette(rng, rng.choice([1, 2, 2, 3]))
    total = 1 + n_inc + walls + (1 if top in ("flare", "narrow", "slst") else 0) + (1 if blo else 0)
    cplan = _color_plan(rng, total, colors)
    R = _Rounds("Rnd")
    before = _apply_colors(R, cplan)
    before(1)
    R.add(f"{s} sc in magic ring", s)
    n = s
    for _ in range(n_inc):
        before(R.n + 1)
        R.add(_inc(n, s), n + s)
        n += s
    if blo:
        before(R.n + 1)
        R.add("sc in each st around", n, tag=" (BLO)")
    for _ in range(walls):
        before(R.n + 1)
        R.plain(n)
    if top == "flare":
        before(R.n + 1)
        R.add(_inc(n, s), n + s)
    elif top == "narrow":
        before(R.n + 1)
        R.add(_dec(n, s), n - s)
    elif top == "slst":
        before(R.n + 1)
        R.add("sl st in each st around", n)
    R.note("Fasten off.")
    shape = "cup" if blo else ("hat" if walls < 2 * n_inc else "tube")
    return Sample(shape, _text(shape.capitalize(), colors, R.done()),
                  {"increase_rounds": n_inc, "wall_rounds": walls, "blo_base": blo, "top": top})


def gen_cone(rng: random.Random) -> Sample:
    """Cones and gnome hats: few stitches, increases spread over many rounds."""
    d = rng.choice([2, 3, 3, 4, 6])
    start = d if d >= 3 else 4
    if start % d:
        start = d * 2
    gap = rng.choice([0, 1, 1, 2])
    steps = rng.randint(4, 9)
    colors = _palette(rng, rng.choice([1, 1, 2]))
    R = _Rounds("Rnd")
    total = 1 + steps * (gap + 1) + 1
    cplan = _color_plan(rng, total, colors)
    before = _apply_colors(R, cplan)
    before(1)
    R.add(f"{start} sc in magic ring", start)
    n = start
    for _ in range(steps):
        for _ in range(gap):
            before(R.n + 1)
            R.plain(n)
        before(R.n + 1)
        R.add(_inc(n, d), n + d)
        n += d
    before(R.n + 1)
    R.plain(n, rng.randint(1, 3))
    R.note("Fasten off.")
    return Sample("cone", _text("Cone", colors, R.done()),
                  {"increases_per_step": d, "steps": steps, "gap": gap})


def gen_flat(rng: random.Random) -> Sample:
    """Flat circles (sc or hdc) and ruffles (too many increases)."""
    ruffle = rng.random() < 0.3
    st, s = ("hdc", 8) if (not ruffle and rng.random() < 0.35) else ("sc", 6)
    n_inc = rng.randint(3, 7) if not ruffle else rng.randint(2, 3)
    colors = _palette(rng, rng.choice([1, 2, 2, 3]))
    extra = rng.randint(1, 2) if ruffle else 0
    cplan = _color_plan(rng, 1 + n_inc + extra, colors)
    R = _Rounds("Rnd")
    before = _apply_colors(R, cplan)
    before(1)
    R.add(f"{s} {st} in magic ring", s)
    n = s
    for _ in range(n_inc):
        before(R.n + 1)
        k = n // s - 1
        if st == "sc":
            R.add(_inc(n, s), n + s)
        elif k == 0:
            R.add(f"2 hdc in each st around", n + s)
        else:
            R.add(f"({'hdc' if k == 1 else f'hdc {k}'}, 2 hdc in next st) x{s}", n + s)
        n += s
    for _ in range(extra):  # ruffle: increase in every stitch
        before(R.n + 1)
        R.add(f"inc x{n}", 2 * n)
        n *= 2
    R.note("Fasten off.")
    shape = "ruffle" if ruffle else "flat circle"
    return Sample(shape, _text(shape.capitalize(), colors, R.done()),
                  {"stitch": st, "increase_rounds": n_inc, "ruffle_rounds": extra})


def gen_oval(rng: random.Random) -> Sample:
    """Ovals worked around a chain: flat rugs, or baskets with BLO walls."""
    c = rng.randint(6, 16)          # foundation chain
    m = c - 3                       # stitches along each long side
    n_inc = rng.randint(1, 4)       # increase rounds after round 1
    basket = rng.random() < 0.6
    walls = rng.randint(3, 10) if basket else 0
    colors = _palette(rng, rng.choice([1, 2, 2]))
    cplan = _color_plan(rng, 1 + n_inc + (1 + walls if basket else 0), colors)
    R = _Rounds("Rnd")
    before = _apply_colors(R, cplan)
    R.note(f"Ch {c}.")
    before(1)
    n = 2 * m + 6
    R.add(f"sc in 2nd ch from hook, sc in next {m} ch, 3 sc in last ch, working on the other side "
          f"of the chain, sc in next {m} ch, 2 sc in last ch", n)
    for j in range(n_inc):
        k = j  # sc before each increase in the curved ends
        grp = "inc" if k == 0 else f"({'sc' if k == 1 else f'sc {k}'}, inc)"
        first = "inc" if k == 0 else f"{'sc' if k == 1 else f'sc {k}'}, inc"
        before(R.n + 1)
        R.add(f"{first}, sc in next {m} st, {grp} x3, sc in next {m} st, {grp} x2", n + 6)
        n += 6
    if basket:
        before(R.n + 1)
        R.add("sc in each st around", n, tag=" (BLO)")
        for _ in range(walls):
            before(R.n + 1)
            R.plain(n)
    R.note("Fasten off.")
    shape = "basket" if basket else "oval"
    return Sample(shape, _text(shape.capitalize(), colors, R.done()),
                  {"chain": c, "increase_rounds": n_inc, "wall_rounds": walls})


def gen_rows(rng: random.Random) -> Sample:
    """Rectangles worked in rows, plain or striped."""
    w = rng.randint(6, 30)
    h = rng.randint(4, 30)
    colors = _palette(rng, rng.choice([1, 2, 2, 3]))
    cplan = _color_plan(rng, h, colors)
    R = _Rounds("Row")
    before = _apply_colors(R, cplan)
    R.note(f"Ch {w + 1}.")
    before(1)
    R.add("sc in 2nd ch from hook and in each ch across, ch 1, turn", w)
    for _ in range(h - 1):
        before(R.n + 1)
        R.plain(w, text="sc in each st across, ch 1, turn")
    R.note("Fasten off.")
    shape = "square" if abs(w - h) <= 2 else "rectangle"
    return Sample(shape, _text(shape.capitalize(), colors, R.done()),
                  {"width": w, "rows": h})


FAMILIES: dict[str, tuple[Callable[[random.Random], Sample], float]] = {
    "sphere": (gen_sphere, 0.30),
    "tube": (gen_tube, 0.20),
    "cone": (gen_cone, 0.12),
    "flat": (gen_flat, 0.13),
    "oval": (gen_oval, 0.12),
    "rows": (gen_rows, 0.13),
}


def generate(rng: random.Random, families: Optional[list[str]] = None) -> Sample:
    """One random pattern from the given families (all by default)."""
    names = families or list(FAMILIES)
    weights = [FAMILIES[f][1] for f in names]
    fam = rng.choices(names, weights)[0]
    sample = FAMILIES[fam][0](rng)
    sample.meta["family"] = fam
    return sample


# ------------------------------------------------------------- rendering


def _random_view(rng: random.Random, shape: str) -> tuple[float, float]:
    if shape in ("rectangle", "square"):
        # pieces worked in rows stand in the x-z plane: look at a face, not an edge
        az = rng.choice([0.0, 180.0]) + rng.uniform(-40, 40)
        el = rng.uniform(0, 35)
    elif shape in ("flat circle", "ruffle", "oval"):
        az = rng.uniform(0, 360)
        el = rng.uniform(25, 80)  # flat pieces are photographed from above
    else:
        az = rng.uniform(0, 360)
        el = rng.uniform(-5, 50)
    return round(az, 1), round(el, 1)


def _random_background(rng: random.Random) -> tuple[float, float, float]:
    if rng.random() < 0.4:
        return (1.0, 1.0, 1.0)
    base = rng.uniform(0.75, 0.97)
    return tuple(round(min(1.0, base + rng.uniform(-0.06, 0.06)), 3) for _ in range(3))


def make_sample(index: int, seed: int, out: str, views: int = 4, size: int = 384,
                styles: tuple[str, ...] = ("stitch", "yarn"),
                families: Optional[list[str]] = None, near_misses: int = 0,
                max_tries: int = 5) -> dict:
    """Generate, check and render sample `index`. Returns a result dict.

    With ``near_misses`` > 0, up to that many near-miss versions of the
    pattern (one round more or fewer, one increase round fewer, colours
    swapped) are written too, as wrong answers for preference training."""
    from .model import build_model
    rng = random.Random(seed * 1_000_003 + index)
    sid = f"{index:06d}"
    failures = []
    for _ in range(max_tries):
        sample = generate(rng, families)
        try:
            model = build_model(sample.text)
        except Exception as e:  # noqa: BLE001
            failures.append(f"{sample.shape}: build failed: {type(e).__name__}: {e}")
            continue
        if not model.ok:
            failures.append(f"{sample.shape}: " + "; ".join(str(d) for d in model.graph.errors[:3]))
            continue
        break
    else:
        return {"id": sid, "ok": False, "failures": failures}

    report = model.report()
    dims = report["dimensions_in_stitches"]
    if sample.shape == "cone" and dims["z"] < 0.8 * max(dims["x"], dims["y"]):
        sample.shape = "bowl"  # fast increases make a bowl rather than a cone
        sample.text = sample.text.replace("Title: Cone", "Title: Bowl", 1)

    os.makedirs(os.path.join(out, "patterns"), exist_ok=True)
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "masks"), exist_ok=True)
    with open(os.path.join(out, "patterns", f"{sid}.txt"), "w") as f:
        f.write(sample.text + "\n")
    with open(os.path.join(out, "patterns", f"{sid}.json"), "w") as f:
        ir = model.to_ir()
        if sample.shape == "bowl" and ir.get("name") == "Cone":
            ir["name"] = "Bowl"
        json.dump(ir, f, indent=1)
    misses = []
    if near_misses > 0:
        from .nearmiss import near_miss_texts
        found = near_miss_texts(sample.text)
        random.Random(seed * 1_000_003 + index + 7_919).shuffle(found)
        os.makedirs(os.path.join(out, "near_misses"), exist_ok=True)
        for kind, text in found[:near_misses]:
            rel = os.path.join("near_misses", f"{sid}_{kind.replace(' ', '_')}.txt")
            with open(os.path.join(out, rel), "w") as f:
                f.write(text + "\n")
            misses.append({"kind": kind, "pattern_file": rel, "pattern": text})
    rows = []
    for v in range(views):
        view = _random_view(rng, sample.shape)
        style = rng.choice(list(styles))
        bg = _random_background(rng)
        res = model.render(view, size=size, style=style, background=bg)
        img_rel = os.path.join("images", f"{sid}_{v}.png")
        mask_rel = os.path.join("masks", f"{sid}_{v}.png")
        res.save(os.path.join(out, img_rel))
        Image.fromarray(res.mask.astype("uint8") * 255).save(os.path.join(out, mask_rel))
        rows.append({
            "id": sid, "image": img_rel, "mask": mask_rel,
            "pattern_file": os.path.join("patterns", f"{sid}.txt"),
            "ir_file": os.path.join("patterns", f"{sid}.json"),
            "pattern": sample.text, "shape": sample.shape, "family": sample.meta["family"],
            "view": list(view), "style": style, "background": list(bg),
            "stitches": report["total_stitches"],
            "dimensions": {k: round(x, 2) for k, x in dims.items()},
            "params": {k: x for k, x in sample.meta.items() if k != "family"},
            "pattern_sha1": hashlib.sha1(sample.text.encode()).hexdigest(),
            "near_misses": [{"kind": x["kind"], "pattern_file": x["pattern_file"]} for x in misses],
        })
    return {"id": sid, "ok": True, "rows": rows, "failures": failures, "shape": sample.shape,
            "misses": misses}


def build_dataset(n: int, out: str, seed: int = 0, views: int = 4, size: int = 384,
                  styles: tuple[str, ...] = ("stitch", "yarn"), workers: int = 1,
                  families: Optional[list[str]] = None, dedupe: bool = True,
                  progress: bool = True, near_misses: int = 0) -> dict:
    """Write `n` samples to `out` and return stats.

    With ``near_misses`` > 0 it also writes ``pairs.jsonl``: one line per image
    and near miss, with the right pattern as ``chosen`` and the near miss as
    ``rejected``, ready for preference training (DPO and the like)."""
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    args = [(i, seed, out, views, size, tuple(styles), families, near_misses) for i in range(n)]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_star, args, chunksize=4))
    else:
        results = []
        for k, a in enumerate(args):
            results.append(_star(a))
            if progress and (k + 1) % 10 == 0:
                print(f"{k + 1}/{n}", file=sys.stderr)
    stats: dict = {"requested": n, "written": 0, "images": 0, "duplicates": 0, "gave_up": 0,
                   "rejected_attempts": 0, "shapes": {}, "rejections": []}
    if near_misses > 0:
        stats.update({"pairs": 0, "near_miss_kinds": {}, "without_near_misses": 0})
    seen = set()
    pairs = open(os.path.join(out, "pairs.jsonl"), "w") if near_misses > 0 else None
    with open(os.path.join(out, "dataset.jsonl"), "w") as f:
        for r in results:
            stats["rejected_attempts"] += len(r["failures"])
            stats["rejections"] += r["failures"][:2]
            if not r["ok"]:
                stats["gave_up"] += 1
                continue
            h = r["rows"][0]["pattern_sha1"]
            if dedupe and h in seen:
                stats["duplicates"] += 1
                _remove_sample(out, r)
                continue
            seen.add(h)
            stats["written"] += 1
            stats["images"] += len(r["rows"])
            stats["shapes"][r["shape"]] = stats["shapes"].get(r["shape"], 0) + 1
            for row in r["rows"]:
                f.write(json.dumps(row) + "\n")
            if pairs is None:
                continue
            if not r["misses"]:
                stats["without_near_misses"] += 1
            for miss in r["misses"]:
                stats["near_miss_kinds"][miss["kind"]] = stats["near_miss_kinds"].get(miss["kind"], 0) + 1
                for row in r["rows"]:
                    pairs.write(json.dumps({
                        "id": row["id"], "image": row["image"], "mask": row["mask"],
                        "kind": miss["kind"],
                        "chosen_file": row["pattern_file"], "rejected_file": miss["pattern_file"],
                        "chosen": row["pattern"], "rejected": miss["pattern"],
                    }) + "\n")
                    stats["pairs"] += 1
    if pairs is not None:
        pairs.close()
    stats["rejections"] = stats["rejections"][:20]
    stats["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def _star(a):
    return make_sample(*a)


def _remove_sample(out: str, r: dict):
    for row in r["rows"]:
        for key in ("image", "mask"):
            p = os.path.join(out, row[key])
            if os.path.exists(p):
                os.remove(p)
    for ext in ("txt", "json"):
        p = os.path.join(out, "patterns", f"{r['id']}.{ext}")
        if os.path.exists(p):
            os.remove(p)
    for miss in r.get("misses", []):
        p = os.path.join(out, miss["pattern_file"])
        if os.path.exists(p):
            os.remove(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate synthetic (image, pattern) training pairs.")
    ap.add_argument("--n", type=int, default=100, help="number of patterns")
    ap.add_argument("--out", default="data/synth", help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--views", type=int, default=4, help="renders per pattern")
    ap.add_argument("--size", type=int, default=384, help="image size in pixels")
    ap.add_argument("--styles", default="stitch,yarn", help="render styles: stitch, yarn, surface")
    ap.add_argument("--families", default="", help=f"comma list from {','.join(FAMILIES)}")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--no-dedupe", action="store_true")
    ap.add_argument("--near-misses", type=int, default=0,
                    help="near-miss patterns per sample, written to pairs.jsonl for preference training")
    a = ap.parse_args(argv)
    fams = [x.strip() for x in a.families.split(",") if x.strip()] or None
    for fam in fams or []:
        if fam not in FAMILIES:
            ap.error(f"unknown family {fam!r}")
    stats = build_dataset(a.n, a.out, seed=a.seed, views=a.views, size=a.size,
                          styles=tuple(s.strip() for s in a.styles.split(",") if s.strip()),
                          workers=a.workers, families=fams, dedupe=not a.no_dedupe,
                          near_misses=a.near_misses)
    print(json.dumps({k: v for k, v in stats.items() if k != "rejections"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
