"""Command line interface: ``crochet <command> ...`` (or ``python -m crochet_engine``)."""

from __future__ import annotations

import argparse
import json
import sys

from .render import NAMED_VIEWS


def _read(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    with open(path) as f:
        return f.read()


def _views(spec: str):
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if item in NAMED_VIEWS:
            out.append(item)
        else:
            az, el = item.split(":")
            out.append((float(az), float(el)))
    return out


def cmd_parse(a):
    from .ir import pattern_to_dict
    from .parser import loads
    pat = loads(_read(a.pattern))
    print(json.dumps(pattern_to_dict(pat), indent=2))
    if pat.warnings:
        for w in pat.warnings:
            print("warning:", w, file=sys.stderr)


def cmd_validate(a):
    from .graph import build_graph
    from .parser import loads
    g = build_graph(loads(_read(a.pattern)))
    s = g.summary()
    s["valid"] = not g.errors
    print(json.dumps(s, indent=2))
    return 0 if not g.errors else 1


def _model(a):
    from .model import build_model
    from .solver import SolverConfig
    cfg = SolverConfig(iterations=a.iterations) if getattr(a, "iterations", None) else None
    return build_model(_read(a.pattern), cfg)


def cmd_render(a):
    m = _model(a)
    views = _views(a.views)
    if len(views) == 1 and not a.sheet:
        m.render(views[0], size=a.size, style=a.style).save(a.output, transparent=a.transparent)
    else:
        m.render_sheet(views, size=a.size, style=a.style, cols=a.cols).save(a.output)
    for d in m.diagnostics:
        print(d, file=sys.stderr)
    print(a.output)


def cmd_export(a):
    from .export import export_model
    m = _model(a)
    export_model(m, a.output, style=a.style)
    print(a.output)


def cmd_compare(a):
    from .compare import compare_models, compare_to_image
    from .model import build_model
    ma = build_model(_read(a.pattern))
    if a.image:
        res = compare_to_image(ma, a.image, return_visual=bool(a.visual))
        vis = res.details.pop("_visual", None)
        if vis is not None:
            vis.save(a.visual)
    elif a.other:
        res = compare_models(ma, build_model(_read(a.other)))
    else:
        print("compare needs a second pattern or --image", file=sys.stderr)
        return 2
    print(json.dumps(res.to_dict(), indent=2))


def cmd_report(a):
    m = _model(a)
    print(json.dumps(m.report(), indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="crochet", description="Crochet pattern -> 3D model engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("parse", help="print the parsed pattern as JSON IR")
    s.add_argument("pattern", help="pattern file (.txt or .json), or - for stdin")
    s.set_defaults(fn=cmd_parse)

    s = sub.add_parser("validate", help="check stitch counts and structure (exit 1 on errors)")
    s.add_argument("pattern")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("report", help="build the 3D model and print a summary")
    s.add_argument("pattern")
    s.add_argument("--iterations", type=int)
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("render", help="render the pattern to a PNG")
    s.add_argument("pattern")
    s.add_argument("-o", "--output", default="render.png")
    s.add_argument("--views", default="front,right,top,iso",
                   help="comma list of named views (%s) or az:el pairs" % ",".join(NAMED_VIEWS))
    s.add_argument("--size", type=int, default=384)
    s.add_argument("--style", choices=["stitch", "yarn", "surface"], default="stitch")
    s.add_argument("--cols", type=int)
    s.add_argument("--sheet", action="store_true", help="contact sheet even for one view")
    s.add_argument("--transparent", action="store_true", help="transparent background (single view)")
    s.add_argument("--iterations", type=int)
    s.set_defaults(fn=cmd_render)

    s = sub.add_parser("export", help="export .glb/.obj/.ply/.html/.json")
    s.add_argument("pattern")
    s.add_argument("-o", "--output", required=True)
    s.add_argument("--style", choices=["stitch", "yarn", "surface"], default="stitch")
    s.add_argument("--iterations", type=int)
    s.set_defaults(fn=cmd_export)

    s = sub.add_parser("compare", help="score a pattern against another pattern or an image")
    s.add_argument("pattern")
    s.add_argument("other", nargs="?", help="reference pattern")
    s.add_argument("--image", help="target image (photo / drawing)")
    s.add_argument("--visual", help="save a side-by-side comparison PNG (image mode)")
    s.set_defaults(fn=cmd_compare)

    a = p.parse_args(argv)
    rc = a.fn(a)
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
