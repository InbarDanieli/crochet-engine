"""Stitch dimensions and colour names.

All lengths are measured in "stitch widths": one single crochet (sc) is
1.0 wide.  Heights are chosen so that the classic flat-circle recipes lie
flat: 6 sc increases per round for sc, 8 for hdc, 12 for dc.  For a flat
circle the radius grows by (increases per round) / (2*pi) each round, which
must equal the stitch height.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StitchSpec:
    name: str
    height: float
    width: float
    description: str


STITCHES: dict[str, StitchSpec] = {
    "ch": StitchSpec("ch", 0.0, 0.9, "chain"),
    "slst": StitchSpec("slst", 0.3, 0.9, "slip stitch"),
    "sc": StitchSpec("sc", 0.96, 1.0, "single crochet (UK: dc)"),
    "hdc": StitchSpec("hdc", 1.3, 1.0, "half double crochet (UK: htr)"),
    "dc": StitchSpec("dc", 1.9, 1.0, "double crochet (UK: tr)"),
    "tr": StitchSpec("tr", 2.6, 1.0, "treble crochet (UK: dtr)"),
    "dtr": StitchSpec("dtr", 3.3, 1.0, "double treble crochet"),
    "bobble": StitchSpec("bobble", 1.9, 1.25, "bobble / puff / popcorn"),
    # Virtual nodes created by the builder.
    "ring": StitchSpec("ring", 0.0, 0.0, "magic ring centre"),
    "close": StitchSpec("close", 0.0, 0.0, "gathered closing point"),
}

BASIC_STITCHES = ("slst", "sc", "hdc", "dc", "tr", "dtr", "bobble")

# compound name -> (base stitch, parents consumed, stitches made)
COMPOUND: dict[str, tuple[str, int, int]] = {
    "inc": ("sc", 1, 2),
    "dec": ("sc", 2, 1),
    "dec3": ("sc", 3, 1),
    "hdcinc": ("hdc", 1, 2),
    "hdcdec": ("hdc", 2, 1),
    "dcinc": ("dc", 1, 2),
    "dcdec": ("dc", 2, 1),
    "dcdec3": ("dc", 3, 1),
    "trinc": ("tr", 1, 2),
    "trdec": ("tr", 2, 1),
}


def spec(kind: str) -> StitchSpec:
    return STITCHES.get(kind, STITCHES["sc"])


# A palette of common yarn colour names (lower case) -> hex.
COLOR_NAMES: dict[str, str] = {
    "white": "#f4f1ea", "cream": "#f3e9cf", "ivory": "#f6f1dc", "ecru": "#e8dcc0",
    "off white": "#efeadb", "beige": "#d9c3a0", "tan": "#c8a57a", "camel": "#b98a4f",
    "black": "#232323", "charcoal": "#3b3b3e", "grey": "#9a9a9a", "gray": "#9a9a9a",
    "light grey": "#c9c9c9", "light gray": "#c9c9c9", "dark grey": "#5d5d5d",
    "dark gray": "#5d5d5d", "silver": "#bdbdc2",
    "red": "#c8312f", "dark red": "#8a1f22", "burgundy": "#72202b", "maroon": "#6e2230",
    "pink": "#ef9bb5", "light pink": "#f6c3d2", "hot pink": "#e3417f", "rose": "#d8738d",
    "magenta": "#c2307e", "coral": "#ef7c63", "salmon": "#f19a7f", "peach": "#f6bf9a",
    "orange": "#ee7d2b", "rust": "#b4532a", "terracotta": "#c26a47",
    "yellow": "#f4cf3a", "mustard": "#d4a62a", "gold": "#d9a92e", "lemon": "#f7e36b",
    "light yellow": "#f8e58c",
    "green": "#4f9a4a", "light green": "#9bcf7d", "dark green": "#2e5e34",
    "olive": "#7d7d3a", "sage": "#9cae88", "mint": "#a8dcc0", "lime": "#a5cf3c",
    "forest green": "#2c5530", "emerald": "#2a8a5c", "teal": "#2b8a8a",
    "turquoise": "#3cb8b2", "aqua": "#6fd0d0", "cyan": "#4cc3d9",
    "blue": "#3b6fc4", "light blue": "#9cc3e8", "baby blue": "#b6d4ef", "sky blue": "#86bde6",
    "dark blue": "#233f7a", "navy": "#1f2e57", "navy blue": "#1f2e57", "royal blue": "#2e4fb3",
    "denim": "#4b6c9a",
    "purple": "#7b4aa3", "lavender": "#b9a3d8", "lilac": "#c3a6d6", "violet": "#7b4fb8",
    "plum": "#6b3561", "mauve": "#b07d98",
    "brown": "#7a4f2c", "light brown": "#a77a51", "dark brown": "#4e3220",
    "chocolate": "#5a3a24", "caramel": "#b97a3c", "copper": "#b1693a",
}

DEFAULT_COLOR = "#e0c9a6"


def parse_hex(c: str) -> tuple[float, float, float]:
    c = c.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def resolve_color(name: str | None, palette: dict[str, str] | None = None) -> str:
    """Turn a colour label, name or hex string into a hex string."""
    if not name:
        return DEFAULT_COLOR
    key = name.strip().lower()
    palette = {k.lower(): v for k, v in (palette or {}).items()}
    seen = set()
    while key in palette and key not in seen:  # labels may alias other labels
        seen.add(key)
        key = palette[key].strip().lower()
    if key.startswith("#") and len(key) in (4, 7):
        return key
    if key in COLOR_NAMES:
        return COLOR_NAMES[key]
    # "light blue yarn" -> try the longest known name contained in the text
    best = None
    for cname in COLOR_NAMES:
        if cname in key and (best is None or len(cname) > len(best)):
            best = cname
    return COLOR_NAMES[best] if best else DEFAULT_COLOR
