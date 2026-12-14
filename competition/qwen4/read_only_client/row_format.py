"""Alternative, reversible displays of rectangular JSON tool results. Standard library only."""

import json
import re

MODES = ("plain", "lines", "markdown", "tsv", "numeric")
NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{0,63}")


def _unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("Duplicate field")
    return d


def _name(s):
    return NAME.fullmatch(s) is not None


def _json(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False)


def _grid(text):
    data = json.loads(text, object_pairs_hook=_unique)
    if type(data) is not dict or len(data) != 1:
        return
    name, rows = next(iter(data.items()))
    if not _name(name) or type(rows) is not list or not 3 <= len(rows) <= 128:
        return
    if type(rows[0]) is not dict or not 2 <= len(rows[0]) <= 32:
        return
    keys = list(rows[0])
    if not all(map(_name, keys)):
        return
    for r in rows:
        if type(r) is not dict or r.keys() != rows[0].keys():
            return
        for v in r.values():
            if type(v) not in (str, bool, int, type(None)):
                return
            if isinstance(v, str) and ("|" in v or "<" in v or ">" in v):
                return
    numeric = [k for k in keys if all(type(r[k]) is int for r in rows)]
    if numeric:
        return name, rows, keys, numeric


def display(text, mode):
    """Keep row order and all values, skip non-tabular and unsupported content."""
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "plain" or type(text) is not str or len(text) > 131072:
        return text
    try:
        grid = _grid(text)
    except (ValueError, RecursionError):
        return text
    if not grid:
        return text
    name, rows, keys, numeric = grid
    if mode == "lines":
        return "{" + _json(name) + ": [\n" + ",\n".join(map(_json, rows)) + "\n]}"
    if mode == "numeric":
        keys = numeric + [k for k in keys if k not in numeric]
    cells = [[_json(r[k]) for k in keys] for r in rows]
    if mode == "markdown":
        table = [keys, ["---"] * len(keys), *cells]
        body = "\n".join("| " + " | ".join(row) + " |" for row in table)
    else:
        body = "\n".join("\t".join(row) for row in [keys, *cells])
    return name + ":\n" + body


def prepare(messages, mode):
    """Return a request view. The stored transcript and tool calls stay intact."""
    return [
        dict(m, content=display(m["content"], mode)) if m.get("role") == "tool" and "content" in m else m
        for m in messages
    ]
