"""One record per line, every column, exact on the way back in.

The pipeline's own exports are unreadable by construction: a body holds one paragraph per line, so a
single article is ~17 physical lines inside one CSV field, and 121,419 articles occupy 2,019,892
lines. Spreadsheet applications either refuse the file or split those records, which makes an article
look like garbage. This module writes the same rows with every newline in every field replaced by a
visible paragraph marker, so a record is a line and a line is a record - and reads them back by
restoring the newlines, which is what keeps paragraph counts (``body_paras``, ``BODY_002``,
``BODY_003``) valid across a stage handoff.

The marker is verified while writing, never assumed: a field that already contains it would decode
into a paragraph break that was never there, so :func:`write_readable` raises
:class:`MarkerCollision` naming the row and column instead of writing a store that lies. Each file
gets a `.json` manifest beside it recording the marker, the columns and the row count, which is both
the reader's parameter and the audit trail.

This is the pipeline's handoff format, not only a view: every stage writes one pair of files -
`<step>.accepted.csv` and `<step>.rejected.csv`, identical headers, one pass, via
:func:`split_readable`. A step's output is therefore a file a human can open, and its rejects are
the pool the same step re-works on the next run. Read with :func:`iter_readable` and write with
:class:`Writer`, and the paragraph counts stay exact all the way from scraping to labeling.

    from supescrapper.readable import write_readable, iter_readable

    write_readable("1_scraping/exports/scraped.accepted.csv", header, rows)
    for row in iter_readable("1_scraping/exports/scraped.accepted.csv"):
        ...   # row["body_text"] has its newlines back, byte for byte
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

PARA_MARK = " ‖ "        # DOUBLE VERTICAL LINE, spaced: reads as a paragraph break
NEWLINES = ("\r\n", "\r", "\n")
csv.field_size_limit(2 ** 31 - 1)


class ReadableError(ValueError):
    """The rows could not be stored losslessly."""


class MarkerCollision(ReadableError):
    """A field already contains the paragraph marker, so the format could not be lossless."""


@dataclass
class Manifest:
    path: str
    marker: str
    columns: list
    rows: int
    bytes: int


def manifest_path(path: Path | str) -> Path:
    """`x.csv` -> `x.json`, the sidecar that records how `x.csv` was flattened."""
    path = Path(path)
    return path.with_suffix(".json")


def flatten(text: str, marker: str = PARA_MARK) -> str:
    """Every newline in one field becomes the visible paragraph marker."""
    if not text:
        return text or ""
    for nl in NEWLINES:
        text = text.replace(nl, "\n")
    return text.replace("\n", marker)


def unflatten(text: str, marker: str = PARA_MARK) -> str:
    """The inverse of :func:`flatten`: each marker becomes exactly one newline."""
    if not text or not marker:
        return text or ""
    return text.replace(marker, "\n")


def write_readable(path: Path | str, header: Iterable[str], rows: Iterable[dict],
                   marker: str = PARA_MARK) -> Manifest:
    """Stream `rows` to `path` as one record per line and write its manifest.

    `rows` is consumed once, so a corpus that does not fit in memory is fine. See :class:`Writer`
    for the two refusals this makes: a column the header does not name, and a field that already
    contains the marker.
    """
    with Writer(path, header, marker) as w:
        for row in rows:
            w.add(row)
    return w.manifest


class Writer:
    """One readable file, written a row at a time and renamed into place only when it is complete.

    A stage that dies mid-export must not leave a truncated handoff that the next stage reads as
    data, so rows land on a `.tmp` sibling and `close()` renames. Nothing is buffered: the point of
    the class is that 121,419 bodies are never in memory at once.
    """

    def __init__(self, path: Path | str, header: Iterable[str], marker: str = PARA_MARK):
        self.path = Path(path)
        self.header = list(header)
        self.marker = marker
        self.rows = 0
        self.manifest: Manifest | None = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        self._fh = self.tmp.open("w", encoding="utf-8-sig", newline="")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(self.header)

    def add(self, row: dict) -> None:
        extra = [k for k in row if k not in self.header and k is not None]
        if extra:
            raise ReadableError(f"row {self.rows} has columns {extra[:4]} that the header does not name")
        values = []
        for col in self.header:
            raw = row.get(col)
            raw = "" if raw is None else str(raw)
            if self.marker in raw:
                raise MarkerCollision(
                    f"row {self.rows} column {col!r} already contains {self.marker!r}; "
                    "pass a different marker or clean the text")
            values.append(flatten(raw, self.marker))
        self._writer.writerow(values)
        self.rows += 1

    def close(self) -> Manifest:
        self._fh.close()
        os.replace(self.tmp, self.path)
        self.manifest = Manifest(path=str(self.path), marker=self.marker, columns=self.header,
                                 rows=self.rows, bytes=self.path.stat().st_size)
        manifest_path(self.path).write_text(json.dumps(asdict(self.manifest), indent=1),
                                            encoding="utf-8")
        return self.manifest

    def abort(self) -> None:
        try:
            self._fh.close()
        except OSError:
            pass
        self.tmp.unlink(missing_ok=True)

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


def pair(path: Path | str, kind: str) -> Path:
    """`exports/scraped.csv` + `accepted` -> `exports/scraped.accepted.csv`, one step's two files."""
    p = Path(path)
    return p.with_name(f"{p.stem}.{kind}.csv")


def split_readable(rows: Iterable[dict], header: Iterable[str], accept,
                   out: Path | str, marker: str = PARA_MARK) -> dict:
    """Write `rows` to `out.accepted.csv` and `out.rejected.csv` in one pass, split by `accept`.

    Both files carry the identical header, so a rejected row can be concatenated back with the
    accepted ones or fed to the next run of the same stage without a translation step. `accept`
    returns truthy for a row the stage is done with; anything else is the re-run pool, which is why
    the rejected file keeps every column rather than only the url.
    """
    accepted, rejected = pair(out, "accepted"), pair(out, "rejected")
    with Writer(accepted, header, marker) as good, Writer(rejected, header, marker) as bad:
        for row in rows:
            (good if accept(row) else bad).add(row)
    return {"accepted": good.manifest, "rejected": bad.manifest,
            "accepted_path": accepted, "rejected_path": rejected,
            "rows": good.rows + bad.rows}


def read_manifest(path: Path | str) -> dict:
    """The file's own manifest, or `{}` for a legacy multi-line export that never had one."""
    try:
        return json.loads(manifest_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def iter_readable(path: Path | str, marker: str | None = None) -> Iterator[dict]:
    """Yield rows with newlines restored, using the marker recorded in the file's manifest.

    A file with no manifest is read as the plain CSV it is: `flatten` has nothing to do twice, so
    the same call site works on the pipeline's new handoff and on the wide exports already on disk.
    """
    path = Path(path)
    chosen = marker if marker is not None else read_manifest(path).get("marker") or PARA_MARK
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            yield {k: unflatten(v or "", chosen) for k, v in row.items()}


def lines_in(path: Path | str) -> int:
    """Physical lines in a file - the proof that a record is a line."""
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return fh.read().count("\n")


def columns_in(path: Path | str) -> list:
    """The file's own header, from its manifest when it has one.

    A tool that re-exports a file it did not create needs to keep that file's schema rather than
    impose its own, and the manifest already records exactly what was written.
    """
    man = read_manifest(path)
    if man.get("columns"):
        return list(man["columns"])
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return next(csv.reader(fh))


def records_in(path: Path | str) -> int:
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return sum(1 for _ in csv.DictReader(fh))
