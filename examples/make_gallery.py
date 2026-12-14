"""Render every example pattern into docs/gallery.png (and docs/gallery_yarn.png)."""

import glob
import os
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from crochet_engine import build_model  # noqa: E402


def main(style="surface", out=None, size=220):
    out = out or os.path.join(HERE, "..", "docs", "gallery.png" if style == "surface" else f"gallery_{style}.png")
    tiles = []
    for path in sorted(glob.glob(os.path.join(HERE, "*.txt"))):
        m = build_model(open(path).read())
        im = m.render((35, 25) if "scarf" not in path and "triangle" not in path else (20, 10),
                      size=size, style=style).to_pil()
        d = ImageDraw.Draw(im)
        d.text((6, 4), os.path.basename(path)[:-4], fill=(70, 70, 70))
        tiles.append(im)
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * size), "white")
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * size, (k // cols) * size))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out)
    print(out)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["surface"]))
