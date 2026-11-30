"""Turn experiment rows and research findings into a Markdown report."""

from __future__ import annotations

import datetime as dt


def table(rows: list[dict], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    return head + "\n".join("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |" for r in rows)


def build_report(title: str, sections: list[tuple[str, str]]) -> str:
    out = [f"# {title}", f"_Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M UTC}_", ""]
    for heading, body in sections:
        out += [f"## {heading}", "", body.strip(), ""]
    return "\n".join(out)
