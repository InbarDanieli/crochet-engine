"""Near-miss variants of a pattern, and a benchmark for the reward gap.

A near miss is a pattern that is almost right: one round too many or too
few, increases stopped one round early, or the colours swapped.  A good
reward scores the right pattern clearly above its near misses, so a model
trained on it learns the details and not only the rough shape.

``near_misses(pattern)`` returns valid variants, each with a short label.
``python -m crochet_engine.nearmiss`` measures the gap between the right
pattern and its near misses, against a rendered image and against the
reference pattern.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import time
from typing import Optional

from .ir import Repeat, Ring, Work


def _row_counts(pattern):
    from .model import build_model
    m = build_model(pattern)
    return m, [p["row_counts"] for p in m.report()["parts"]]


def _is_plain(row) -> bool:
    """A row that makes exactly one stitch per parent (sc around, etc.)."""
    def plain(ops):
        for op in ops:
            if isinstance(op, Work):
                if op.make != op.consume:
                    return False
            elif isinstance(op, Repeat):
                if not plain(op.ops):
                    return False
            elif isinstance(op, Ring):
                return False
        return True
    return bool(row.ops) and plain(row.ops)


def _shaping(row) -> int:
    """+1 for an increase row, -1 for a decrease row, 0 otherwise."""
    def walk(ops):
        inc = dec = False
        for op in ops:
            if isinstance(op, Work):
                inc |= op.make > op.consume
                dec |= op.make < op.consume
            elif isinstance(op, Repeat):
                i, d = walk(op.ops)
                inc |= i
                dec |= d
        return inc, dec
    inc, dec = walk(row.ops)
    return 1 if inc and not dec else (-1 if dec and not inc else 0)


def _relabel(part):
    for i, r in enumerate(part.rows):
        r.label = f"Rnd {i + 1}" if part.mode != "row" else f"Row {i + 1}"


def _variants(pattern):
    """Yield (label, pattern) candidates; validity is checked by the caller."""
    for pi, part in enumerate(pattern.parts):
        rows = part.rows
        plain = [i for i, r in enumerate(rows) if i > 0 and _is_plain(r)]
        if plain:
            i = plain[len(plain) // 2]
            p = copy.deepcopy(pattern)
            p.parts[pi].rows.insert(i, copy.deepcopy(rows[i]))
            _relabel(p.parts[pi])
            yield "one round more", p
            p = copy.deepcopy(pattern)
            del p.parts[pi].rows[i]
            _relabel(p.parts[pi])
            yield "one round fewer", p
        incs = [i for i, r in enumerate(rows) if i > 0 and _shaping(r) == 1]
        if len(incs) >= 2:
            # stop increasing one round early: drop the last increase round and
            # let later rows follow the smaller count
            i = incs[-1]
            p = copy.deepcopy(pattern)
            del p.parts[pi].rows[i]
            for r in p.parts[pi].rows[i:]:
                r.expected = None
            _relabel(p.parts[pi])
            yield "one increase round fewer", p
            # one more increase round, like the last one
            p = copy.deepcopy(pattern)
            extra = copy.deepcopy(rows[i])
            p.parts[pi].rows.insert(i + 1, extra)
            for r in p.parts[pi].rows[i + 1:]:
                r.expected = None
            _relabel(p.parts[pi])
            yield "one increase round more", p
    if len(pattern.colors) >= 2:
        keys = list(pattern.colors)
        p = copy.deepcopy(pattern)
        vals = [p.colors[k] for k in keys]
        p.colors = dict(zip(keys, vals[1:] + vals[:1]))
        yield "colours swapped", p


def near_misses(pattern) -> list[tuple[str, object]]:
    """Valid near-miss variants of ``pattern`` (text, dict or Pattern)."""
    from .model import build_model
    from .parser import loads
    if isinstance(pattern, str):
        pattern = loads(pattern)
    _, base_counts = _row_counts(pattern)
    out = []
    for label, p in _variants(pattern):
        try:
            m = build_model(p)
        except Exception:  # noqa: BLE001 - an unbuildable variant is skipped
            continue
        if m.graph.errors or m.report()["total_stitches"] == 0:
            continue
        counts = [q["row_counts"] for q in m.report()["parts"]]
        if counts == base_counts and label != "colours swapped":
            continue
        out.append((label, p))
    return out


# ------------------------------------------------------- text form ----

_ROW = re.compile(r"^(Rnds?|Rows?)\s+(\d+)(?:\s*-\s*(\d+))?(\s*\([A-Za-z]+\))?\s*:\s*(.*?)\s*(?:\((\d+)\))?\s*$")
_COLORS = re.compile(r"^(Colou?rs?\s*:\s*)(.*)$", re.I)


def _expand(text: str):
    """Split a pattern into lines, with every row range written out."""
    items = []
    for line in text.splitlines():
        m = _ROW.match(line.strip())
        if not m:
            items.append(("line", line))
            continue
        word, a, b, tag, body, _ = m.groups()
        word = word.rstrip("s")
        for _ in range(int(a), int(b or a) + 1):
            items.append(("row", (word, tag or "", body)))
    return items


def _join(items, counts) -> str:
    """Number the rows again, state the counts, and merge runs of the same row."""
    out, k, i, ci = [], 1, 0, 0
    while i < len(items):
        kind, val = items[i]
        if kind == "line":
            out.append(val)
            i += 1
            continue
        j = i
        while (counts is not None and j + 1 < len(items) and items[j + 1] == items[i]
               and counts[ci + j + 1 - i] == counts[ci]):
            j += 1
        word, tag, body = val
        n = j - i + 1
        label = f"{word} {k}" if n == 1 else f"{word}s {k}-{k + n - 1}"
        out.append(f"{label}{tag}: {body}" + ("" if counts is None else f" ({counts[ci]})"))
        k += n
        ci += n
        i = j + 1
    return "\n".join(out)


def _counts(text: str):
    """Row counts of a one-part pattern, or None if it has problems."""
    from .model import build_model
    try:
        m = build_model(text)
    except Exception:  # noqa: BLE001
        return None
    if m.graph.errors or m.graph.warnings or len(m.report()["parts"]) != 1:
        return None
    counts = m.report()["parts"][0]["row_counts"]
    n_rows = sum(k == "row" for k, _ in _expand(text))
    # a starting chain ("Ch 21.") is a row for the engine but has no row label
    return counts[len(counts) - n_rows:] if len(counts) - n_rows in (0, 1) else None


def near_miss_texts(text: str) -> list[tuple[str, str]]:
    """Near misses of a one-part written pattern, as written patterns.

    Each comes back numbered and with the stitch count of every round stated,
    in the same style as the original, so it can be used as the wrong answer
    in a training pair.  Variants that the engine flags with any error or
    warning are left out."""
    base = _counts(text)
    if base is None:
        return []
    items = _expand(text)
    rows = [i for i, (k, _) in enumerate(items) if k == "row"]

    out = []

    def add(label, new_items):
        draft = _join(new_items, None)
        counts = _counts(draft)
        if counts is None or (counts == base and label != "colours swapped"):
            return
        final = _join(new_items, counts)
        if _counts(final) == counts:
            out.append((label, final))

    unit = "row" if items[rows[0]][1][0].lower() == "row" else "round"
    plains = [r for r in range(1, len(base)) if base[r] == base[r - 1] and items[rows[r]][1][1] == ""]
    if plains:
        r = plains[len(plains) // 2]
        i = rows[r]
        add(f"one {unit} more", items[:i + 1] + [items[i]] + items[i + 1:])
        add(f"one {unit} fewer", items[:i] + items[i + 1:])
    incs = [r for r in range(1, len(base)) if base[r] > base[r - 1]]
    if len(incs) >= 2:
        i = rows[incs[-1]]
        add(f"one increase {unit} fewer", items[:i] + items[i + 1:])
    decs = [r for r in range(1, len(base)) if base[r] < base[r - 1]]
    if len(decs) >= 2:
        i = rows[decs[0]]
        add(f"one decrease {unit} fewer", items[:i] + items[i + 1:])
    for i, (k, v) in enumerate(items):
        if k == "line" and _COLORS.match(v.strip()):
            head, body = _COLORS.match(v.strip()).groups()
            parts = [x.strip() for x in body.split(",")]
            pairs = [x.split("=", 1) for x in parts]
            if len(pairs) >= 2 and all(len(x) == 2 for x in pairs):
                names = [x[1].strip() for x in pairs]
                names = names[1:] + names[:1]
                swapped = head + ", ".join(f"{x[0].strip()} = {n}" for x, n in zip(pairs, names))
                add("colours swapped", items[:i] + [("line", swapped)] + items[i + 1:])
            break
    return out


# ---------------------------------------------------------- benchmark ----

def _bench_one(args):
    idx, text, seed = args
    from .compare import compare_models, evaluate
    from .model import build_model
    from .parser import loads
    rng = random.Random(seed)
    gold = build_model(text)
    az, el = rng.uniform(0, 360), rng.uniform(10, 40)
    img = gold.render((az, el), size=256, background=(1.0, 1.0, 1.0))
    rows = []
    right = evaluate(text, target_image=img.image)
    right_img = right["score"]
    for label, p in near_misses(loads(text)):
        m = build_model(p)
        wrong = evaluate(p, target_image=img.image)
        rows.append({
            "idx": idx, "variant": label,
            "image_right": right_img,
            "image_wrong": wrong["score"],
            "right_metrics": right.get("image", {}), "wrong_metrics": wrong.get("image", {}),
            "ref_wrong": compare_models(gold, m).score,
        })
    return rows


def benchmark(texts: list[str], workers: int = 4, seed: int = 0) -> dict:
    """Score each pattern and its near misses; return the per-variant gaps."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(i, t, seed + i) for i, t in enumerate(texts)]
    rows = []
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            for r in ex.map(_bench_one, jobs):
                rows += r
    else:
        for j in jobs:
            rows += _bench_one(j)
    summary = {}
    for label in sorted({r["variant"] for r in rows}):
        sel = [r for r in rows if r["variant"] == label]
        ig = [r["image_right"] - r["image_wrong"] for r in sel]
        rg = [1.0 - r["ref_wrong"] for r in sel]
        summary[label] = {
            "n": len(sel),
            "image_gap": round(sum(ig) / len(ig), 4),
            "image_right_wins": round(sum(g > 0 for g in ig) / len(ig), 3),
            "reference_gap": round(sum(rg) / len(rg), 4),
        }
    allg = [r["image_right"] - r["image_wrong"] for r in rows]
    allr = [1.0 - r["ref_wrong"] for r in rows]
    summary["all"] = {"n": len(rows), "image_gap": round(sum(allg) / max(1, len(allg)), 4),
                      "image_right_wins": round(sum(g > 0 for g in allg) / max(1, len(allg)), 3),
                      "reference_gap": round(sum(allr) / max(1, len(allr)), 4)}
    return {"summary": summary, "rows": rows}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=24, help="synthetic patterns to test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--families", default="sphere,tube,cone,oval,flat")
    ap.add_argument("--out", help="write the full results as JSON here")
    a = ap.parse_args(argv)
    from .synth import generate
    rng = random.Random(a.seed)
    fams = a.families.split(",")
    texts = [generate(rng, fams).text for _ in range(a.n)]
    t = time.time()
    res = benchmark(texts, a.workers, a.seed)
    print(json.dumps(res["summary"], indent=2))
    print(f"{len(res['rows'])} near misses in {time.time() - t:.0f} s", file=sys.stderr)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
