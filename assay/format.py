"""Tiny formatting helpers for terminal and markdown reports."""

from __future__ import annotations


def pct(value, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def num(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _cell(value) -> str:
    # A bare pipe would split the cell, so escape it (group names may contain one).
    return str(value).replace("|", "\\|")


def table(headers, rows) -> str:
    """Render a GitHub-flavored markdown table."""
    headers = [_cell(h) for h in headers]
    body = [[_cell(c) for c in row] for row in rows]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def wrap_command(parts) -> str:
    """Join command fragments, quoting arguments that contain spaces."""
    out = []
    for part in parts:
        text = str(part)
        out.append(f'"{text}"' if any(ch.isspace() for ch in text) else text)
    return " ".join(out)
