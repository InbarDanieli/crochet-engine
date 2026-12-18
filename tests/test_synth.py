import json
import os
import random

from crochet_engine.graph import build_graph
from crochet_engine.parser import loads
from crochet_engine.synth import FAMILIES, build_dataset, generate


def test_every_family_writes_valid_patterns():
    rng = random.Random(7)
    for fam, (fn, _) in FAMILIES.items():
        for _ in range(25):
            s = fn(rng)
            g = build_graph(loads(s.text))
            assert not g.errors, (fam, s.text, [str(d) for d in g.errors])
            assert not g.warnings, (fam, s.text, [str(d) for d in g.warnings])


def test_generation_is_reproducible():
    a = [generate(random.Random(3)).text for _ in range(5)]
    b = [generate(random.Random(3)).text for _ in range(5)]
    assert a == b


def test_build_dataset_writes_images_and_index(tmp_path):
    out = str(tmp_path / "synth")
    stats = build_dataset(4, out, seed=1, views=2, size=96, workers=1, progress=False)
    assert stats["written"] == 4 and stats["images"] == 8
    rows = [json.loads(line) for line in open(os.path.join(out, "dataset.jsonl"))]
    assert len(rows) == 8
    for r in rows:
        for key in ("image", "mask", "pattern_file", "ir_file"):
            assert os.path.exists(os.path.join(out, r[key]))
        assert r["pattern"].startswith("Title:")


def test_staggered_rounds_match_the_usual_technique():
    from crochet_engine.synth import _shape
    assert _shape(30, 6, "inc") == "(sc 4, inc) x6"
    assert _shape(30, 6, "inc", stagger=True) == "(sc 2, inc, sc 2) x6"
    assert _shape(36, 6, "dec", stagger=True) == "(sc 2, dec, sc 2) x6"
    assert _shape(12, 6, "inc", stagger=True) == "(inc, sc) x6"
    assert _shape(18, 6, "inc", stagger=True) == "(sc, inc, sc) x6"
    assert _shape(24, 6, "inc", stagger=True) == "(sc, inc, sc 2) x6"
    for n, d, op in [(12, 6, "inc"), (18, 6, "inc"), (24, 6, "inc"), (42, 6, "inc"), (16, 2, "inc"), (48, 6, "dec"), (18, 6, "dec")]:
        for stagger in (False, True):
            end = n + d if op == "inc" else n - d
            text = f"Rnd 1: {n} sc in magic ring ({n})\nRnd 2: {_shape(n, d, op, stagger)} ({end})"
            g = build_graph(loads(text))
            assert not g.errors and not g.warnings, (text, [str(x) for x in g.diagnostics])
