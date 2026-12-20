"""Automated reference comparison used as a stand-in rater for the demo.

These are proxy labels, not human gold labels. A trace is decidable when the
dataset's reference answer and the trace's last \\boxed{} value both parse to
a single exact rational number. Decidable traces get label 1 when the two
numbers agree (up to exact equality, harmless rounding at two or more
decimals, or a factor of 100 for percentages) and 0 otherwise.

This is the same numeric comparison used for the reference-answer audit of
OpenR1-Math-220k in the PARC reproducibility artifacts. On OpenR1 the
reference answer is itself sometimes wrong, parsing is narrow on purpose,
and algebraically equal but differently written values (sqrt(2) versus
1.4142, say) count as wrong. Treat the resulting error rates as a property
of this reference comparison on the decidable slice, not as a human
estimate of OpenR1's label noise.
"""

from __future__ import annotations

import re
from fractions import Fraction

_UNIT_WORDS = re.compile(
    r"\s+(?:cm|mm|km|m|in|ft|units?|meters?|centimeters?|millimeters?|"
    r"degrees?|radians?|seconds?|minutes?|hours?|days?|kg|g|grams?|"
    r"square\s+\w+|cubic\s+\w+)\s*$",
    re.IGNORECASE,
)


def extract_boxed_all(text: str) -> list[str]:
    out = []
    i = 0
    while True:
        j = text.find("\\boxed{", i)
        if j < 0:
            break
        k = j + len("\\boxed{")
        depth = 1
        while k < len(text) and depth > 0:
            ch = text[k]
            if ch == "{" and text[k - 1] != "\\":
                depth += 1
            elif ch == "}" and text[k - 1] != "\\":
                depth -= 1
            k += 1
        if depth == 0:
            out.append(text[j + len("\\boxed{"):k - 1])
        i = k
    return out


def parse_meta(s) -> dict | None:
    """Parse a single numeric value. Returns {value: Fraction, decimals: int|None} or None."""
    if s is None:
        return None
    t = str(s).strip()
    if not t or len(t) > 100:
        return None
    t = t.replace("\u2212", "-").replace("\u2013", "-")
    t = re.sub(r"\\left|\\right", "", t)
    t = re.sub(r"\\[,;!:]", "", t)
    t = re.sub(r"\\(?:quad|qquad)", " ", t)
    t = re.sub(r"\\(?:text|mathrm|mathbf|mathit|mbox)\s*\{[^{}]*\}\s*$", "", t)
    t = _UNIT_WORDS.sub("", t)
    t = re.sub(r"\\(?:text|mathrm|mathbf|mathit|mbox)\s*\{([^{}]*)\}", r"\1", t)
    t = t.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
    t = t.replace("$", "").replace(" ", "").replace("~", "").replace("\n", "")
    t = t.strip().rstrip(".,;:")
    if t.startswith("{") and t.endswith("}"):
        t = t[1:-1]
    if re.fullmatch(r"[+-]?\d{1,3},\d{3}(?:\.\d+)?", t):
        t = t.replace(",", "")
    m = re.fullmatch(r"([+-]?)\\d?frac\{\s*([+-]?\d+)\s*\}\{\s*([+-]?\d+)\s*\}", t)
    if m:
        sgn = -1 if m.group(1) == "-" else 1
        num, den = int(m.group(2)), int(m.group(3))
        if den == 0:
            return None
        return {"value": Fraction(sgn * num, den), "decimals": None}
    m = re.fullmatch(r"([+-]?\d+)/([+-]?\d+)", t)
    if m:
        den = int(m.group(2))
        if den == 0:
            return None
        return {"value": Fraction(int(m.group(1)), den), "decimals": None}
    if re.fullmatch(r"[+-]?\d+", t):
        return {"value": Fraction(int(t)), "decimals": 0}
    m = re.fullmatch(r"([+-]?(?:\d+\.\d*|\.\d+))", t)
    if m:
        dec = len(m.group(1).split(".")[1])
        return {"value": Fraction(m.group(1)), "decimals": dec}
    return None


def compare_values(box: dict, ref: dict) -> int:
    """Return 1 when the values match under the proxy's equivalence rules, else 0."""
    b, r = box["value"], ref["value"]
    if b == r:
        return 1
    for val, other in ((b, r), (r, b)):
        d = box["decimals"] if val is b else ref["decimals"]
        if d is not None and d >= 2:
            if abs(val - other) <= Fraction(1, 2 * 10**d):
                return 1
    if b * 100 == r or b == r * 100:
        return 1
    return 0


def proxy_label(reference: str | None, response: str | None) -> int | None:
    """1 if the last boxed numeric answer matches the reference, 0 if it does not, None if undecidable."""
    ref_meta = parse_meta(reference)
    if ref_meta is None or response is None:
        return None
    boxes = extract_boxed_all(str(response))
    if not boxes:
        return None
    box_meta = parse_meta(boxes[-1])
    if box_meta is None:
        return None
    return compare_values(box_meta, ref_meta)
