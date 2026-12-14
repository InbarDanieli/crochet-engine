import pytest

from crochet_engine.graph import build_graph
from crochet_engine.ir import Chain, Repeat, Ring, Skip, Work, pattern_from_dict, pattern_to_dict
from crochet_engine.parser import parse_instructions, parse_pattern


def counts(text):
    g = build_graph(parse_pattern(text))
    return [len(r) for r in g.parts[0].rows], g


@pytest.mark.parametrize("text,expected", [
    ("inc x6", [(1, 2)] * 6),
    ("6 inc", [(1, 2)] * 6),
    ("sc 3", [(1, 1)] * 3),
    ("3 sc", [(1, 1)] * 3),
    ("2 sc in next st", [(1, 2)]),
    ("sc2tog", [(2, 1)]),
    ("invdec", [(2, 1)]),
    ("sc in next 4 sts", [(1, 1)] * 4),
])
def test_simple_ops_expand(text, expected):
    ops = parse_instructions(text)

    def flat(ops):
        for o in ops:
            if isinstance(o, Repeat):
                for _ in range(o.times):
                    yield from flat(o.ops)
            else:
                yield o
    got = [(o.consume, o.make) for o in flat(ops)]
    assert got == expected


def test_magic_ring_variants():
    for text in ["6 sc in magic ring", "MR 6", "6 sc in MR", "magic circle with 6 sc", "sc 6 in mr"]:
        ops = parse_instructions(text)
        assert any(isinstance(o, Ring) and o.n == 6 for o in ops), text


ROUND_VARIANTS = """
R1: 6 sc in MR [6]
R2: 6 inc [12]
R3: [1 sc, 1 inc] x 6 [18]
R4: (2 sc, inc) * 6 (24)
Round 5: *sc in next 3 sts, 2 sc in next st; repeat from * 5 more times. (30 sts)
Rnd 6-10: sc in each st around. (30)
Rnd 11: [sc 3, sc2tog] 6 times (24)
R12: sc 2, invdec, repeat 6 times (18)
R13: sc, dec around (12)
R14: 6 dec (6)
"""


def test_notation_variants_all_match_counts():
    c, g = counts(ROUND_VARIANTS)
    assert c == [6, 12, 18, 24, 30, 30, 30, 30, 30, 30, 24, 18, 12, 6]
    assert not g.errors and not g.warnings


def test_star_repeat_around():
    c, g = counts("Rnd 1: 6 sc in MR\nRnd 2: inc around\nRnd 3: *sc, inc; rep from * around (18)")
    assert c == [6, 12, 18] and not g.errors


def test_range_label_expands():
    c, _ = counts("Rnd 1: 6 sc in mr\nRnds 2-5: sc around (6)")
    assert c == [6, 6, 6, 6, 6]


def test_count_mismatch_is_reported():
    _, g = counts("Rnd 1: 6 sc in MR (6)\nRnd 2: inc x6 (14)")
    assert any("14" in d.message for d in g.errors)


def test_running_out_of_stitches_is_reported():
    _, g = counts("Rnd 1: 6 sc in MR (6)\nRnd 2: sc 8 (8)")
    assert any("ran out" in d.message for d in g.errors)


def test_unworked_stitches_warning():
    _, g = counts("Rnd 1: 6 sc in MR (6)\nRnd 2: inc x6 (12)\nRnd 3: sc 10 (10)")
    assert any("unworked" in d.message for d in g.warnings)


def test_rows_with_foundation_chain(ex):
    c, g = counts(ex("scarf.txt"))
    assert c[0] == 21 and set(c[1:]) == {20} and not g.errors
    assert g.parts[0].mode == "row"


def test_oval_other_side_of_chain(ex):
    c, g = counts(ex("oval.txt"))
    assert c[:4] == [11, 22, 28, 34] and not g.errors
    assert g.parts[0].foundation == "oval"


def test_counts_as_dc_turning_chain(ex):
    c, g = counts(ex("flat_circle.txt"))
    assert c == [12, 24, 36, 48] and not g.errors


def test_turning_chain_and_edge_increases(ex):
    c, g = counts(ex("triangle.txt"))
    assert c == [2] + list(range(2, 26, 2)) and not g.errors


def test_parts_colors_positions(ex):
    pat = parse_pattern(ex("bear.txt"))
    names = [p.name for p in pat.parts]
    assert names == ["Head", "Body", "Left ear", "Right ear", "Snout"]
    assert pat.parts[0].position == (0.0, 0.0, 10.5)
    assert pat.parts[2].color == "c" and pat.parts[2].rotation == (0.0, 150.0, 0.0)


def test_materials_and_abbreviations_are_skipped(ex):
    pat = parse_pattern(ex("mushroom.txt"))
    assert [p.name for p in pat.parts] == ["Cap", "Stem"]
    assert pat.parts[0].stuffed and pat.parts[1].stuffed


def test_make_two_copies():
    pat = parse_pattern("Arm (make 2):\nRnd 1: 6 sc in MR (6)\nRnds 2-5: sc around (6)")
    g = build_graph(pat)
    assert len(g.parts) == 2 and pat.parts[0].copies == 2


def test_blo_round_flag():
    pat = parse_pattern("Rnd 1: 6 sc in MR\nRnd 2: inc x6\nRnd 3 (BLO): sc around\nRnd 4: BLO sc around")
    rows = pat.parts[0].rows
    assert rows[2].loop == "blo"
    g = build_graph(pat)
    assert all(g.nodes[n].loop == "blo" for n in g.parts[0].rows[2])
    assert all(g.nodes[n].loop == "blo" for n in g.parts[0].rows[3])


def test_ir_roundtrip(ex):
    pat = parse_pattern(ex("ball.txt"))
    d = pattern_to_dict(pat)
    pat2 = pattern_from_dict(d)
    assert pattern_to_dict(pat2) == d


def test_json_pattern_with_shorthand(ex):
    from crochet_engine.parser import loads
    g = build_graph(loads(ex("ball.json")))
    assert [len(r) for r in g.parts[0].rows] == [6, 12, 18, 24, 30, 36, 36, 36, 36, 36, 36, 36, 30, 24, 18, 12, 6]
    assert not g.errors
