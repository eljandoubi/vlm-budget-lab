"""CSV and markdown helpers for the result tables."""

from __future__ import annotations

import csv
from pathlib import Path


def _cell(value) -> str:
    return f"{value:.6g}" if isinstance(value, float) else str(value)


def write_csv(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    """Write dict rows with a header; floats keep six significant digits."""
    columns = columns or list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row.get(c, "")) for c in columns])


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def markdown_table(rows: list[list[str]], header: list[str]) -> str:
    """GitHub table from string cells."""
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join("---" for _ in header) + "|")
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def pm(mean: float, std: float, digits: int = 3) -> str:
    """Mean and spread as 'm +/- s'."""
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"
