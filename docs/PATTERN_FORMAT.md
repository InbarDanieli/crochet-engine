# Pattern formats

The engine accepts two inputs:

1. **Written patterns** in standard US crochet notation (`.txt`). These are what people write and what an LLM will usually produce.
2. **JSON IR**: the structured form the text parser produces. It is a good target for constrained or structured LLM output because it has no ambiguity.

`crochet parse pattern.txt` prints the IR for any text pattern. Use it to see exactly how a line was understood.

---

## 1. Written patterns

### Structure

```
Title: Little bear                  <- optional name
Colors: A = light brown, B = #ffeecc  <- colour labels (names or hex)

Head:                               <- a part header ("Head:", "Part: Head", "## Head", "HEAD")
Position: 0, 0, 10.5                <- optional: where the part's centre goes (stitch widths)
Rotate: 0, 150, 0                   <- optional: degrees about x, y, z
With B:                             <- colour for the part / change from here on
Rnd 1: 6 sc in magic ring (6)
...
Arm (make 2):                       <- "(make 2)" builds two copies
```

* Sections named `Materials`, `Abbreviations`, `Notes`, `Gauge`, `Assembly`, `Finishing` and similar are skipped. So are abbreviation definitions such as `sc = single crochet`.
* Notes in a part are kept: `Stuff.` marks the part as stuffed, and `Fasten off and close` closes the last round.
* Every part is worked "upwards" (+z) from its first round, with x to the right, y away from the viewer and z up. A cap worked from its top therefore needs `Rotate: 180, 0, 0` to sit right side up in an assembly.

### Row / round labels

`Rnd 1:`, `Round 1:`, `R1:`, `Row 1:`, `1.`, `1:`. Ranges work as `Rnds 4-7:`, `R4-R7:` or `Rows 3 to 5:`. Tags after the label are understood: `Rnd 6 (BLO):` and `Rnd 5 (white):`.

### Stitch counts

A count at the end of the line is checked against what the instructions actually make. All of these forms work: `(18)`, `[18]`, `(18 sts)`, `= 18`, `- 18 sts`. A mismatch is reported as an error.

### Stitches and operations

| Written | Meaning |
|---|---|
| `6 sc in MR`, `MR 6`, `magic ring with 6 sc` | magic ring with 6 stitches |
| `ch 11` (first line) | foundation chain |
| `sc`, `sc 5`, `5 sc`, `sc in next 5 sts` | single crochet(s) |
| `hdc`, `dc`, `tr`, `dtr`, `sl st` | taller / shorter stitches |
| `inc`, `2 sc in next st`, `3 dc in same st` | several stitches into one stitch |
| `dec`, `sc2tog`, `invdec`, `dc2tog`, `sc3tog` | one stitch over several |
| `sc around`, `sc in each st around`, `sc across` | repeat until the row is used up |
| `sc across to last 2 st` | ...stopping 2 stitches early |
| `(sc, inc) x6`, `[sc 2, inc] * 6`, `(sc, inc) 6 times` | grouped repeat |
| `*sc, inc; rep from * around`, `*sc 2, inc* x 6`, `rep from * 5 more times` | star repeats |
| `sc 2, dec, repeat 6 times` | repeat the whole row so far |
| `sk 2`, `skip next st` | skip stitches |
| `ch 2` in the middle of a row, then `3 dc in ch-sp` | chain spaces |
| `BLO`, `FLO`, `in back loop only` | loop modifier (BLO/FLO rounds fold the fabric) |
| `sc in 2nd ch from hook` | start a row on a chain |
| `ch 1, turn` | turning (makes the part flat, worked in rows) |
| `ch 3 (counts as dc)` | the chain counts as a stitch |
| `join with sl st to first sc` | joined round (the join is not a stitch) |
| `change to B`, `with white`, `in pink` | colour change |

Ambiguous shorthand is resolved against the stated count. If a reading does not match `(count)`, the builder tries the alternatives and keeps the one that matches: a starting `ch 3` counting as a stitch or not, and `sc, inc around` meaning `(sc, inc) around`.

### Worked in rows vs in the round

A part is worked **in rows** (flat, turning) when its labels say `Row` or it turns (`turn`) after a foundation chain. Otherwise it is worked **in the round** (spiral or joined). A chain with no `join` that is followed by rounds is worked around both sides of the chain, giving an oval base.

---

## 2. JSON IR

```json
{
  "name": "Ball",
  "colors": {"A": "#3b6fc4"},
  "parts": [
    {
      "name": "ball",
      "mode": "round",
      "stuffed": true,
      "position": [0, 0, 0],
      "rotation": [0, 0, 0],
      "rows": [
        {"label": "R1", "ops": [{"op": "ring", "stitch": "sc", "n": 6}], "expected": 6},
        {"label": "R2", "ops": [{"op": "repeat", "times": 6, "ops": ["inc"]}], "expected": 12},
        {"label": "R3", "ops": [{"op": "repeat", "times": "fill", "ops": ["sc", "inc"]}], "expected": 18},
        "Rnd 4-6: sc around (18)",
        {"label": "R7", "ops": [{"dec": 9}], "expected": 9, "loop": "blo"}
      ]
    }
  ]
}
```

### Ops

Every op works on a queue of "parent" stitches: the stitches of the previous row that are still waiting to be worked into.

| op | fields | meaning |
|---|---|---|
| `work` | `stitch`, `consume`=1, `make`=1, `loop`, `same`, `space`, `fill`, `reserve` | make `make` stitches, all into the next `consume` parents. sc = 1/1, inc = 1/2, dec = 2/1 |
| `chain` | `n`, `counts_as` | `n` chain stitches |
| `skip` | `n` | skip `n` parents |
| `ring` | `stitch`, `n` | magic ring with `n` stitches |
| `color` | `color` | change colour (a label from `colors`, a colour name, or hex) |
| `repeat` | `ops`, `times` (int or `"fill"`), `reserve` | repeat a group; `"fill"` means "around / across" |

Shorthand is also accepted wherever an op is expected:

* a string is parsed as written notation: `"inc"`, `"sc"`, `"(sc 3, inc) x6"`, `"2 dc in next st"`.
* `{"sc": 5}` means 5 sc, `{"inc": 6}` means 6 increases, and `{"sc": "fill"}` means sc around.
* a whole row can be a string: `"Rnd 4-6: sc around (18)"`.

Row fields: `label`, `ops`, `expected` (stated count), `turn`, `join`, `loop` (`"blo"` or `"flo"` for the whole row), `color` (colour at the start of the row).

Part fields: `name`, `rows`, `mode` (`"round"`, `"row"` or omitted to infer), `stuffed`, `close`, `copies`, `position`, `rotation` and `color`.
