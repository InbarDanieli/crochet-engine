"""Parse written crochet patterns (US terms) into the IR.

Understands the notation commonly used in amigurumi and flat patterns:

    Rnd 1: 6 sc in magic ring (6)
    R2: inc x6 (12)
    Rnd 3: (sc, inc) x 6 [18]
    Rnds 4-7: sc in each st around (18)
    Rnd 8: *sc 2, dec; rep from * around (18)
    Rnd 9: BLO sc around
    Ch 11.
    Row 1: sc in 2nd ch from hook and in each ch across, ch 1, turn. (10)
    Row 2: 2 sc in first st, sc across to last st, 2 sc in last st (12)

plus part headers ("Head:", "Part: Arm (make 2)"), colour definitions
("Colors: A = white, B = #ff8800") and colour changes ("change to B",
"Rnd 5 (pink): ...").
"""

from __future__ import annotations

import copy
import re
from typing import Optional

from .ir import Chain, Color, Part, Pattern, Repeat, Ring, Row, Skip, Work
from .notation import BASIC_STITCHES, COLOR_NAMES, COMPOUND

# ------------------------------------------------------------ normalise ---

_SUBS: list[tuple[str, str]] = [
    (r"[‘’´`]", "'"),
    (r"[–—−]", "-"),
    (r"×", " x "),
    (r"\(\s*counts? as (?:an? |the |first |1 |one )*([a-z]+)[^)]*\)", r" countsas \1 "),
    (r"\((?:\s*(?:does not|doesn't|do not|don't|not) count[^)]*)\)", " nocount "),
    (r"\b(?:the )?(\d+)(?:st|nd|rd|th)? (?:ch|chain)s? from (?:the )?hook", r" fromhook \1 "),
    (r"\b(?:magic|adjustable|sliding|slip) (?:ring|circle|loop)\b|\bmagic\b|\bm\.?r\b|\bmc\b(?! *[:=])", " mr "),
    (r"\bsingle crochets?\b", " sc "),
    (r"\bhalf[- ]?double crochets?\b", " hdc "),
    (r"\bdouble treble(?: crochets?)?\b", " dtr "),
    (r"\b(?:treble|triple)(?: crochets?)?\b", " tr "),
    (r"\bdouble crochets?\b", " dc "),
    (r"\bslip ?stitch(?:es)?\b|\bsl\.? ?sts?\b|\bss\b|\bslst\b", " slst "),
    (r"\b(?:bobble|puff|popcorn)(?: stitch(?:es)?)?s?\b", " bobble "),
    (r"\binv(?:isible)?\.? ?dec(?:rease)?s?\b|\bsc ?2 ?tog\b|\bsc ?dec\b", " dec "),
    (r"\bsc ?3 ?tog\b", " dec3 "),
    (r"\bhdc ?2 ?tog\b|\bhdc ?dec\b", " hdcdec "),
    (r"\bdc ?3 ?tog\b", " dcdec3 "),
    (r"\bdc ?2 ?tog\b|\bdc ?dec\b", " dcdec "),
    (r"\btr ?2 ?tog\b", " trdec "),
    (r"\bincreases?\b|\bincs?\b", " inc "),
    (r"\bdecreases?\b|\bdecs?\b", " dec "),
    (r"\bfront loops? only\b|\bfront loops?\b|\bflo\b|\bfl\b", " flo "),
    (r"\bback loops? only\b|\bback loops?\b|\bblo\b|\bbl\b", " blo "),
    (r"\bchains?\b|\bch\b\.?", " ch "),
    (r"\bstitch(?:es)?\b|\bsts?\b", " st "),
    (r"\bspaces?\b|\bsps?\b", " sp "),
    (r"\btimes\b|\btime\b", " x "),
    (r"\b(?:repeat|rep)(?:eat)?\b", " rep "),
    (r"\b(?:skip|sk)\b", " sk "),
    (r"\bevery\b", " each "),
    (r"\b(\d+)(?:st|nd|rd|th)\b", r" \1 "),
    (r"\bx(\d+)\b", r" x \1 "),
    (r"\b(\d+)x\b", r" \1 x "),
    (r"\b(\d+)(sc|hdc|dc|tr|dtr|inc|dec|ch|slst|sk)\b", r" \1 \2 "),
    (r"\b(sc|hdc|dc|tr|dtr|inc|dec|ch|slst|sk)(\d+)\b", r" \1 \2 "),
    (r"\bonce\b", " 1 x "),
    (r"\btwice\b", " 2 x "),
    (r"\bfirst\b", " first "),
]
_SUBS_C = [(re.compile(a, re.I), b) for a, b in _SUBS]

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}

KIND_WORDS = set(BASIC_STITCHES) | set(COMPOUND) | {"ch", "sk", "mr"}
FILL_WORDS = {"around", "across", "remaining", "rest", "end", "each", "all", "every"}
NOTE_WORDS = {"stuff", "stuffing", "fasten", "close", "weave", "tail", "sew", "pull", "embroider",
              "insert", "attach", "cut", "finish"}


def normalize(text: str) -> str:
    s = " " + text.lower() + " "
    for word, num in _NUM_WORDS.items():
        s = re.sub(rf"\b{word}\b", str(num), s)
    for rx, rep in _SUBS_C:
        s = rx.sub(rep, s)
    return re.sub(r"\s+", " ", s).strip()


def tokenize(s: str) -> list[str]:
    return re.findall(r"\d+|#[0-9a-f]{3,6}\b|[a-z]+|[(),;\[\]*.:{}]", s)


# --------------------------------------------------------- body parser ---

class _Ctx:
    def __init__(self, colors: dict[str, str]):
        self.colors = colors
        self.turn = False
        self.join = False
        self.notes: list[str] = []
        self.warnings: list[str] = []
        self.loop: Optional[str] = None
        self.last_kind: Optional[str] = None


_OPEN = {"(": ")", "[": "]", "{": "}"}


def _read_times(toks: list[str], i: int) -> tuple[Optional[object], int]:
    """After a group: 'x 6', '6 x', '* 6', 'rep 5 more x', 'around'. Returns (times, i).

    times: int, "fill" or None (= not given)."""
    n = len(toks)
    j = i
    if j < n and toks[j] == "rep":
        j += 1
    if j < n and toks[j] in ("x", "*") and j + 1 < n and toks[j + 1].isdigit():
        return int(toks[j + 1]), j + 2
    if j < n and toks[j].isdigit():
        k = j + 1
        more = False
        if k < n and toks[k] in ("more", "additional"):
            more, k = True, k + 1
        if k < n and toks[k] == "x":
            return int(toks[j]) + (1 if more else 0), k + 1
        if j > i:  # "rep 6"
            return int(toks[j]) + (1 if more else 0), k
        if k >= n or toks[k] in (",", ";", ".", ")", "]"):
            return int(toks[j]), k  # "(sc, inc) 6"
    k = j
    while k < n and toks[k] in ("in", "the", "to", "of", "st", "next", "each", "same", "manner", "way"):
        k += 1
    if k < n and toks[k] in ("around", "across", "end"):
        return "fill", k + 1
    return None, i


def _find_star_end(toks: list[str], i: int) -> tuple[int, int, object, int]:
    """toks[i] == '*'. Returns (body_start, body_end, times, next_index)."""
    n = len(toks)
    j = i + 1
    while j < n:
        if toks[j] == "*" and toks[j - 1] != "from":
            body_end = j
            times, nxt = _read_times(toks, j + 1)
            if times is None:
                # "*sc, inc*, rep from * 5 more times" handled below
                k = j + 1
                while k < n and toks[k] in (",", ";", "."):
                    k += 1
                if k < n and toks[k] == "rep":
                    t2, n2 = _parse_rep_from(toks, k)
                    return i + 1, body_end, t2, n2
                times = 1
            return i + 1, body_end, times, nxt
        if toks[j] == "rep" and j + 2 < n and toks[j + 1] == "from" and toks[j + 2] == "*":
            body_end = j
            while body_end > i + 1 and toks[body_end - 1] in (",", ";", "."):
                body_end -= 1
            times, nxt = _parse_rep_from(toks, j)
            return i + 1, body_end, times, nxt
        j += 1
    return i + 1, n, 1, n


def _parse_rep_from(toks: list[str], k: int) -> tuple[object, int]:
    """toks[k] == 'rep'.  Parses 'rep from * 5 more x' / 'rep from * around' / 'to last 2 st'."""
    n = len(toks)
    j = k + 1
    if j < n and toks[j] == "from":
        j += 1
    if j < n and toks[j] == "*":
        j += 1
    if j < n and toks[j].isdigit():
        num = int(toks[j])
        j += 1
        more = False
        if j < n and toks[j] in ("more", "additional"):
            more = True
            j += 1
        if j < n and toks[j] == "x":
            j += 1
        return (num + 1 if more else num), j
    # "to last 2 st" / "around" / "across" / "to end"
    m = j
    while m < n and toks[m] in ("to", "the", "in", "of", "each", "st", "next"):
        m += 1
    if m < n and toks[m] == "last" and m + 1 < n and toks[m + 1].isdigit():
        end = m + 2
        if end < n and toks[end] == "st":
            end += 1
        return ("fill", int(toks[m + 1])), end
    if m < n and toks[m] == "last":
        end = m + 1
        if end < n and toks[end] == "st":
            end += 1
        return ("fill", 1), end
    if m < n and toks[m] in ("around", "across", "end"):
        return "fill", m + 1
    return "fill", j


def _make_repeat(ops: list, times) -> Repeat:
    if isinstance(times, tuple):
        return Repeat(ops, None, int(times[1]))
    if times == "fill":
        return Repeat(ops, None)
    return Repeat(ops, int(times))


def _parse_seq(toks: list[str], i: int, closer: Optional[str], ctx: _Ctx) -> tuple[list, int]:
    ops: list = []
    clause: list[str] = []

    def flush():
        if clause:
            ops.extend(_interpret_clause(clause, ctx))
            clause.clear()

    n = len(toks)
    while i < n:
        t = toks[i]
        if closer is not None and t == closer:
            flush()
            return ops, i
        if t in _OPEN:
            flush()
            sub, j = _parse_seq(toks, i + 1, _OPEN[t], ctx)
            i = j + 1
            times, i = _read_times(toks, i)
            if not sub:
                continue
            ops.append(_make_repeat(sub, 1 if times is None else times))
            continue
        if t == "*":
            flush()
            bs, be, times, nxt = _find_star_end(toks, i)
            sub, _ = _parse_seq(toks[bs:be], 0, None, ctx)
            if sub:
                ops.append(_make_repeat(sub, times))
            i = nxt
            continue
        if t == "rep" and i + 1 < n and (toks[i + 1] in ("from", "*", "around", "across")
                                         or (toks[i + 1].isdigit() and not clause)
                                         or (toks[i + 1].isdigit() and i + 2 < n and toks[i + 2] in ("x", "more"))):
            # "rep from * ..." without an opening star: repeat everything so far in this row.
            flush()
            times, i = _parse_rep_from(toks, i)
            if ops:
                body = list(ops)
                ops.clear()
                ops.append(_make_repeat(body, times))
            continue
        if t in (",", ";", ".", ":", "and", "then") or t in (")", "]", "}"):
            # a bare number after a comma is a times suffix for the previous group, e.g.
            # "(sc, inc), 6 x" -- rare, handled by _read_times when directly after group.
            flush()
            i += 1
            continue
        clause.append(t)
        i += 1
    flush()
    return ops, i


def _split_kinds(toks: list[str]) -> list[list[str]]:
    """Split a clause such as ['sc', '2', 'inc'] into ['sc','2'], ['inc']."""
    idx = [k for k, t in enumerate(toks) if t in KIND_WORDS]
    # merge "dc inc" / "hdc dec" style compound
    merged = []
    for k in idx:
        if merged and k == merged[-1] + 1 and toks[merged[-1]] in BASIC_STITCHES and toks[k] in ("inc", "dec"):
            continue
        merged.append(k)
    idx = merged
    if "mr" in toks or len(idx) <= 1:
        return [toks]
    # "ch 3, sk 2" etc are split by commas; here we split stuff like "sc 2 inc"
    pieces = []
    start = 0
    for a, b in zip(idx, idx[1:]):
        # tokens between kinds a and b: numbers belong to previous kind unless previous
        # kind already had a leading number.
        cut = b
        if b - 1 > a and toks[b - 1].isdigit():
            prev_has_pre = a - 1 >= start and toks[a - 1].isdigit()
            between_has_words = any(not t.isdigit() for t in toks[a + 1:b - 1])
            if prev_has_pre or between_has_words:
                cut = b - 1
        # "2 sc in next st" -> one kind; "sc in next st, inc" comma-split already.
        pieces.append(toks[start:cut])
        start = cut
    pieces.append(toks[start:])
    return [p for p in pieces if p]


def _color_in_clause(toks: list[str], ctx: _Ctx) -> Optional[str]:
    labels = {k.lower() for k in ctx.colors}
    for k, t in enumerate(toks):
        prev = toks[k - 1] if k else ""
        two = t + " " + toks[k + 1] if k + 1 < len(toks) else None
        if t.startswith("#"):
            return t
        if prev in ("color", "colour", "with", "to", "using") or (prev == "in" and t not in ("next", "each", "the", "same", "mr", "blo", "flo", "first", "last", "st", "ch", "sp")):
            if two and two in COLOR_NAMES:
                return two
            if t in COLOR_NAMES or t in labels:
                return t
            if prev in ("color", "colour") and len(t) <= 3:
                return t
        if t in ("mc", "cc", "cc1", "cc2") and t in labels:
            return t
    return None


def _interpret_clause(toks: list[str], ctx: _Ctx) -> list:
    toks = [t for t in toks if t not in ("the", "a", "an", "of", "work", "into", "stitch", "yarn")]
    if not toks:
        return []
    out: list = []
    if "turn" in toks:
        ctx.turn = True
    if "join" in toks or ("slst" in toks and ("first" in toks or "beginning" in toks or "beg" in toks) and "to" in toks):
        ctx.join = True
        if "slst" in toks or "join" in toks:
            # "join with sl st to first sc" is not a counted stitch
            if not any(t in toks for t in ("sc", "hdc", "dc", "tr")) or "to" in toks:
                return out
    if "countsas" in toks:
        k = toks.index("countsas")
        kind = toks[k + 1] if k + 1 < len(toks) else "dc"
        if kind in BASIC_STITCHES:
            ctx.last_kind = kind
            return [Chain(1, counts_as=kind)]
    # "ch" used as a place to work into ("sc in next 8 ch", "in each ch across") is a target
    toks = list(toks)
    for k, t in enumerate(toks):
        if t == "ch" and k > 0 and (not (k + 1 < len(toks) and toks[k + 1].isdigit())
                                    or toks[k - 1] in ("in", "each", "next", "last", "first", "same", "following", "remaining")
                                    or (toks[k - 1].isdigit() and k > 1 and toks[k - 2] in ("next", "last", "first", "following", "remaining"))):
            if not (k + 1 < len(toks) and toks[k + 1] == "sp"):
                toks[k] = "st"
    # "sc in 2nd ch from hook and in each ch across": the second clause reuses the stitch
    if not any(t in KIND_WORDS for t in toks) and ctx.last_kind and (
            "fromhook" in toks or (("in" in toks or "across" in toks or "around" in toks)
                                   and (set(toks) & (FILL_WORDS | {"next", "st", "last", "first"})))):
        toks = [ctx.last_kind] + toks
    col = _color_in_clause(toks, ctx)
    if col and ("change" in toks or "switch" in toks or "with" in toks or "using" in toks
                or "color" in toks or "colour" in toks or not any(t in KIND_WORDS for t in toks)):
        out.append(Color(col))
    if not any(t in KIND_WORDS or t == "countsas" for t in toks):
        words = set(toks)
        if words & NOTE_WORDS:
            ctx.notes.append(" ".join(toks))
        elif words & {"blo", "flo"} and not (words - {"blo", "flo", "in", "working", "only", "for", "this", "round", "row", "rnd"}):
            ctx.loop = "blo" if "blo" in words else "flo"
        elif any(t.isdigit() for t in toks) and not out and not ({"turn", "join"} & words):
            ctx.warnings.append(f"could not understand '{' '.join(toks)}'")
        return out
    for piece in _split_kinds(toks):
        out.extend(_interpret_piece(piece, ctx))
    for o in reversed(out):
        if isinstance(o, Work):
            ctx.last_kind = o.stitch if (o.consume, o.make) == (1, 1) else ctx.last_kind
            break
        if isinstance(o, Repeat) and o.ops and isinstance(o.ops[-1], Work):
            ctx.last_kind = o.ops[-1].stitch
            break
    return out


def _interpret_piece(t: list[str], ctx: _Ctx) -> list:
    loop = "blo" if "blo" in t else ("flo" if "flo" in t else None)
    out: list = []

    # leading "fromhook N": skip N-1 chains
    if "fromhook" in t:
        k = t.index("fromhook")
        if k + 1 < len(t) and t[k + 1].isdigit() and int(t[k + 1]) > 1:
            out.append(Skip(int(t[k + 1]) - 1))
        t = t[:k] + t[k + 2:]

    if "countsas" in t:
        k = t.index("countsas")
        kind = t[k + 1] if k + 1 < len(t) else "dc"
        if kind in BASIC_STITCHES:
            out.append(Chain(1, counts_as=kind))
            return out

    kinds = [x for x in t if x in KIND_WORDS]
    if not kinds:
        return out

    # ---- magic ring ---------------------------------------------------
    if "mr" in t or "ring" in t:
        base = next((x for x in t if x in BASIC_STITCHES), "sc")
        nums = [int(x) for x in t if x.isdigit()]
        n = nums[0] if nums else 0
        out.append(Ring(base, n))
        return out

    kind = kinds[0]
    if kind in BASIC_STITCHES and len(kinds) > 1 and kinds[1] in ("inc", "dec"):
        kind = kind + kinds[1]
        if kind not in COMPOUND:
            kind = kinds[1]
    ki = t.index(kinds[0])
    pre = [int(x) for x in t[:ki] if x.isdigit()]
    pre_n = pre[-1] if pre else None
    post_n = None
    j = ki + 1
    while j < len(t) and t[j] in ("inc", "dec"):
        j += 1
    if j < len(t) and t[j].isdigit() and (j + 1 >= len(t) or t[j + 1] != "x"):
        post_n = int(t[j])
    times = None
    for k, x in enumerate(t):
        if x == "x" and k + 1 < len(t) and t[k + 1].isdigit():
            times = int(t[k + 1])
        elif x.isdigit() and k + 1 < len(t) and t[k + 1] == "x":
            times = int(x)
    if times is not None and pre_n == times and t.index(str(times)) < ki and "x" in t[:ki]:
        pre_n = None
    next_n = None
    for k, x in enumerate(t):
        if x in ("next", "last", "following") and k + 1 < len(t) and t[k + 1].isdigit():
            next_n = int(t[k + 1])
        elif x == "each" and k + 2 < len(t) and t[k + 1] == "next" and t[k + 2].isdigit():
            next_n = int(t[k + 2])
    if next_n is not None and post_n == next_n:
        post_n = None
    fill = any(x in FILL_WORDS for x in t) and next_n is None
    reserve = 0
    if "last" in t:
        k = t.index("last")
        if "to" in t[:k] or "across" in t[:k] or "until" in t[:k]:
            fill = True
            reserve = int(t[k + 1]) if k + 1 < len(t) and t[k + 1].isdigit() else 1
    same = "same" in t
    space = "sp" in t

    # ---- chain / skip -------------------------------------------------
    if kind == "ch" and not space:
        n = post_n or pre_n or 1
        if times:
            n *= times
        out.append(Chain(n, counts_as="none" if "nocount" in t else None))
        return out
    if kind == "sk":
        n = post_n or pre_n or next_n or 1
        out.append(Skip(n))
        return out
    if kind == "ch" and space:
        kind = "sc"  # "in ch sp" without a stitch word -- unusual; assume sc

    # ---- stitches -----------------------------------------------------
    if kind in COMPOUND:
        base, consume, make = COMPOUND[kind]
        count = post_n or pre_n or next_n or 1
    else:
        base, consume, make = kind, 1, 1
        count = 1
        # "2 sc in next st", "3 dc in same st", "2 sc in each st around"
        into_one = (pre_n is not None and pre_n > 1 and
                    (same or space or "next" in t or "each" in t or "last" in t or "first" in t
                     or "following" in t or "in" in t[ki:]))
        if into_one and next_n is None:
            make = pre_n
            count = 1
        elif into_one and next_n is not None:
            make = pre_n
            count = next_n
        else:
            count = pre_n or post_n or next_n or 1
    if times:
        count *= times
    w = Work(base, 0 if same else consume, make, loop=loop or ctx.loop, same=same, space=space)
    if fill and not same:
        w.fill = True
        w.reserve = reserve
        out.append(w)
    elif count == 1:
        out.append(w)
    else:
        out.append(Repeat([w], count))
    return out


def parse_instructions(text: str, colors: Optional[dict] = None) -> list:
    """Parse the body of one row (no label) into a list of ops."""
    ctx = _Ctx(colors or {})
    ops, _ = _parse_seq(tokenize(normalize(text)), 0, None, ctx)
    return ops


# ----------------------------------------------------------- lines ------

_LABEL = re.compile(
    r"^\s*(rounds?|rnds?|rows?|r)\.?\s*(\d+)"
    r"(?:\s*(?:-|to|through|thru|&|and)\s*(?:rounds?|rnds?|rows?|r)?\.?\s*(\d+))?"
    r"\s*((?:\([^)]*\)\s*)*)\s*[:.)\-]?\s*",
    re.I)
_NUM_LABEL = re.compile(r"^\s*(\d+)(?:\s*-\s*(\d+))?\s*[:.)]\s+")
_COUNT_PAREN = re.compile(r"[(\[{]\s*(?:=\s*)?(\d+)\s*(?:st|sts|stitches|sc|hdc|dc|tr|total)?\s*\.?\s*[)\]}]", re.I)
_COUNT_TAIL = re.compile(r"(?:=|-|:|–|—)\s*(\d+)\s*(?:st|sts|stitches|sc|hdc|dc)?\s*\.?\s*$", re.I)
_COUNT_STS = re.compile(r"\b(\d+)\s*(?:sts|stitches)\s*(?:total|in total)?\s*\.?\s*$", re.I)
_HEADER_SKIP = re.compile(r"^(materials?|supplies|abbreviations?|notes?|gauge|tools|yarn|hook|size|finished size|assembly|finishing|instructions?|pattern|special stitches|terms|legend|difficulty|skill level)\b", re.I)
_MAKE_N = re.compile(r"\(?\s*make\s+(\d+)\s*\)?|\bx\s*(\d+)\s*$|\((\d+)\s*pieces?\)", re.I)
_POS = re.compile(r"^\s*(?:position|place|pos|offset)\s*[:=]?\s*\(?\s*(-?[\d.]+)[\s,]+(-?[\d.]+)[\s,]+(-?[\d.]+)\s*\)?", re.I)
_ROT = re.compile(r"^\s*(?:rotate|rotation|rot)\s*[:=]?\s*\(?\s*(-?[\d.]+)[\s,]+(-?[\d.]+)[\s,]+(-?[\d.]+)\s*\)?", re.I)


def _extract_count(body: str) -> tuple[Optional[int], str]:
    """Find the stated stitch count, e.g. '(18)' / '[18 sts]' / '= 18' / '- 18 sts'."""
    m = None
    for mm in _COUNT_PAREN.finditer(body):
        m = mm
    if m is not None:
        before = body[:m.start()].rstrip()
        # "(sc, inc) x (6)" style -- a count right after 'x' is a repeat, not the total
        if not re.search(r"(?:\bx|\*)\s*$", before, re.I):
            return int(m.group(1)), body[:m.start()] + " " + body[m.end():]
    m2 = _COUNT_TAIL.search(body)
    if m2 and not re.search(r"\b(?:ch|sc|hdc|dc|tr|inc|dec|x|next|last|from)\s*$", body[:m2.start()], re.I):
        return int(m2.group(1)), body[:m2.start()]
    m3 = _COUNT_STS.search(body)
    if m3 and not re.search(r"\b(?:next|last|in|from|over|across)\s*$", body[:m3.start()].strip(), re.I):
        return int(m3.group(1)), body[:m3.start()]
    return None, body


def _is_header(line: str) -> Optional[tuple[str, int]]:
    s = line.strip()
    m = re.match(r"^(?:#+\s*|part\s*[:\-]\s*|piece\s*[:\-]\s*|section\s*[:\-]\s*)(.+)$", s, re.I)
    name = None
    if m:
        name = m.group(1).strip(" :")
    else:
        stripped = s.rstrip(":").strip()
        norm = normalize(stripped)
        toks = tokenize(norm)
        has_stitch = any(t in KIND_WORDS for t in toks)
        if not has_stitch and not _LABEL.match(s) and not _NUM_LABEL.match(s):
            if s.endswith(":") and len(stripped.split()) <= 6:
                name = stripped
            elif _MAKE_N.search(s) and len(stripped.split()) <= 6:
                name = stripped
            elif stripped.isupper() and 1 <= len(stripped.split()) <= 4 and not any(c.isdigit() for c in stripped):
                name = stripped
    if not name:
        return None
    copies = 1
    mm = _MAKE_N.search(name)
    if mm:
        copies = int(next(g for g in mm.groups() if g))
        name = _MAKE_N.sub("", name).strip(" :-()")
    return name.strip() or "part", copies


def _parse_color_defs(line: str, colors: dict) -> bool:
    s = line.strip()
    m = re.match(r"^colou?rs?\s*[:\-]\s*(.+)$", s, re.I)
    if m:
        for item in re.split(r"[,;]", m.group(1)):
            kv = re.split(r"\s*(?:=|:|-|is)\s*", item.strip(), maxsplit=1)
            if len(kv) == 2 and kv[0] and kv[1]:
                colors[kv[0].strip().lower()] = kv[1].strip().lower()
        return True
    m = re.match(r"^(?:colou?r\s+([a-z0-9]{1,8})|(mc|cc\d?|main colou?r|contrast colou?r))\s*[:=\-]\s*(.+)$", s, re.I)
    if m:
        key = (m.group(1) or m.group(2)).lower()
        key = {"main color": "mc", "main colour": "mc", "contrast color": "cc", "contrast colour": "cc"}.get(key, key)
        colors[key] = m.group(3).strip().lower()
        return True
    return False


def _row_tags(tags: str, colors: dict) -> tuple[Optional[str], Optional[str]]:
    loop = color = None
    for tag in re.findall(r"\(([^)]*)\)", tags or ""):
        t = normalize(tag)
        if "blo" in t.split():
            loop = "blo"
        elif "flo" in t.split():
            loop = "flo"
        key = t.replace("color", "").replace("colour", "").strip()
        if key in COLOR_NAMES or key in {k.lower() for k in colors} or key.startswith("#"):
            color = key
    return loop, color


def parse_row_text(body: str, label: str = "", colors: Optional[dict] = None, line_no: int = 0) -> list[Row]:
    """Parse one instruction line (with or without a label) into Row objects."""
    colors = colors or {}
    labels = [label] if label else [""]
    m = _LABEL.match(body)
    tags = ""
    if m:
        kind = m.group(1).lower()
        a = int(m.group(2))
        b = int(m.group(3)) if m.group(3) else a
        prefix = "Row" if kind.startswith("row") else "Rnd"
        labels = [f"{prefix} {k}" for k in range(a, max(a, b) + 1)]
        tags = m.group(4) or ""
        body = body[m.end():]
    else:
        m2 = _NUM_LABEL.match(body)
        if m2:
            a = int(m2.group(1))
            b = int(m2.group(2)) if m2.group(2) else a
            labels = [f"R{k}" for k in range(a, max(a, b) + 1)]
            body = body[m2.end():]
    loop_tag, color_tag = _row_tags(tags, colors)
    # line-level colour prefix "With B, ..." / "In pink:" / "(white)" anywhere
    expected, body = _extract_count(body)
    # parenthetical colour tags inside the body, e.g. "sc around (in white)"
    for tag in re.findall(r"\(([^)]*)\)", body):
        tn = normalize(tag).replace("in ", "").replace("with ", "").strip()
        if tn in COLOR_NAMES or tn in {k.lower() for k in colors}:
            color_tag = color_tag or tn
            body = body.replace(f"({tag})", " ")
    ctx = _Ctx(colors)
    norm = normalize(body)
    toks = tokenize(norm)
    # whole-row loop modifiers: "BLO:" / "working in BLO," at the start
    if toks[:1] in (["blo"], ["flo"]) and len(toks) > 1 and toks[1] in (":", ","):
        loop_tag = toks[0]
        toks = toks[2:]
    ctx.loop = loop_tag
    ops, _ = _parse_seq(toks, 0, None, ctx)
    rows = []
    for lab in labels:
        rows.append(Row(ops=copy.deepcopy(ops), label=lab, expected=expected, turn=ctx.turn, join=ctx.join,
                        loop=ctx.loop, color=color_tag, line=line_no, source=body.strip()))
    if rows:
        rows[0].__dict__.setdefault("_notes", ctx.notes)
        rows[0].__dict__["_warnings"] = ctx.warnings
        rows[0].__dict__["_notes"] = ctx.notes
    return rows


def parse_pattern(text: str, name: str = "pattern") -> Pattern:
    """Parse a whole written pattern into a Pattern IR."""
    pat = Pattern(name=name)
    part: Optional[Part] = None
    skipping = False

    def cur_part() -> Part:
        nonlocal part
        if part is None:
            part = Part(name="main")
            pat.parts.append(part)
        return part

    for line_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip().lstrip("-•*>").strip() if not raw.strip().startswith("*") or _LABEL.match(raw.strip().lstrip("*")) else raw.strip()
        line = re.sub(r"\*\*|__", "", line)  # markdown bold
        if not line or line.startswith("//") or line.startswith("%"):
            continue
        if line.startswith("#") and not re.match(r"^#+\s*\S", line):
            continue
        if re.match(r"^(?:title|name|pattern name)\s*[:\-]\s*(.+)$", line, re.I):
            pat.name = re.match(r"^(?:title|name|pattern name)\s*[:\-]\s*(.+)$", line, re.I).group(1).strip()
            continue
        if _parse_color_defs(line, pat.colors):
            continue
        if re.match(r"^(?:with|using|change to|switch to|in)\s+(?:colou?r\s+)?[a-z#0-9 ]{1,20}\s*[:.,]?\s*$", line, re.I):
            ctx = _Ctx(pat.colors)
            col = _color_in_clause(tokenize(normalize(line)), ctx)
            if col is None:
                cand = re.sub(r"^(?:with|using|change to|switch to|in)\s+(?:colou?r\s+)?", "", line.strip(" :.,"), flags=re.I).lower()
                if cand in COLOR_NAMES or cand in pat.colors or len(cand) <= 3:
                    col = cand
            if col is not None:
                p = cur_part()
                if p.rows:
                    p.rows[-1].ops.append(Color(col))
                else:
                    p.color = col
                continue
        hdr = _is_header(line)
        if hdr:
            hname, copies = hdr
            if _HEADER_SKIP.match(hname):
                skipping = True
                continue
            skipping = False
            part = Part(name=hname, copies=copies)
            pat.parts.append(part)
            continue
        if skipping:
            continue
        m = _POS.match(line)
        if m:
            cur_part().position = tuple(float(x) for x in m.groups())
            continue
        m = _ROT.match(line)
        if m:
            cur_part().rotation = tuple(float(x) for x in m.groups())
            continue
        if re.search(r"\s=\s|^\w{1,6}\s*=\s", line) and not _LABEL.match(line):
            continue  # abbreviation definition like "sc = single crochet"
        low = normalize(line)
        if re.match(r"^(?:mode|worked)\s*[:=]?\s*(?:in\s+)?(rows?|rounds?|rnds?)", low):
            cur_part().mode = "row" if "row" in low else "round"
            continue
        rows = parse_row_text(line, colors=pat.colors, line_no=line_no)
        notes = rows[0].__dict__.pop("_notes", []) if rows else []
        warns = rows[0].__dict__.pop("_warnings", []) if rows else []
        p = cur_part()
        for note in notes:
            if "stuff" in note:
                p.stuffed = True
            if re.search(r"\bclose\b|pull tight|weave", note):
                p.close = True
            pat.notes.append(f"[{p.name}] {note}")
        for w in warns:
            pat.warnings.append(f"line {line_no}: {w}")
        if rows and rows[0].ops:
            p.rows.extend(rows)
        elif rows and rows[0].color and p.rows:
            p.rows[-1].ops.append(Color(rows[0].color))
        elif rows and not notes and not rows[0].ops and _LABEL.match(line):
            pat.warnings.append(f"line {line_no}: no stitches understood in '{line}'")
        elif rows and not rows[0].ops and (rows[0].turn or rows[0].join) and p.rows:
            p.rows[-1].turn = p.rows[-1].turn or rows[0].turn
            p.rows[-1].join = p.rows[-1].join or rows[0].join
        else:
            # colour changes written on their own line: "Change to white."
            ctx = _Ctx(pat.colors)
            col = _color_in_clause(tokenize(low), ctx)
            if col and p.rows and re.search(r"change|switch|with|using", low):
                p.rows[-1].ops.append(Color(col))
    # drop empty parts (e.g. a header with nothing under it)
    pat.parts = [p for p in pat.parts if p.rows]
    return pat


def loads(text_or_json) -> Pattern:
    """Parse a pattern from text, a JSON string, or a dict."""
    import json
    from .ir import pattern_from_dict
    if isinstance(text_or_json, Pattern):
        return text_or_json
    if isinstance(text_or_json, dict):
        return pattern_from_dict(text_or_json)
    s = str(text_or_json)
    st = s.lstrip()
    if st.startswith("{"):
        return pattern_from_dict(json.loads(s))
    return parse_pattern(s)
