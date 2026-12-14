import json
import os

from crochet_engine.cli import main
from tests.conftest import EXAMPLES


def test_cli_validate_and_render(tmp_path, capsys):
    ball = os.path.join(EXAMPLES, "ball.txt")
    assert main(["validate", ball]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] and out["total_stitches"] == 432
    png = tmp_path / "r.png"
    assert main(["render", ball, "-o", str(png), "--size", "64", "--views", "iso"]) == 0
    assert png.stat().st_size > 0


def test_cli_validate_fails_on_bad_counts(tmp_path, capsys):
    p = tmp_path / "bad.txt"
    p.write_text("Rnd 1: 6 sc in MR (6)\nRnd 2: inc x6 (13)\n")
    assert main(["validate", str(p)]) == 1


def test_cli_parse_outputs_ir(capsys):
    main(["parse", os.path.join(EXAMPLES, "cup.txt")])
    d = json.loads(capsys.readouterr().out)
    assert d["parts"][0]["rows"][5]["loop"] == "blo"
