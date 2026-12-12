from collections.abc import Iterator
from csv import DictReader
from dataclasses import dataclass
from datetime import datetime
from io import TextIOWrapper
from pathlib import Path
from typing import TextIO
from zipfile import ZipFile


@dataclass(frozen=True)
class NewsHeadline:
    published_at: datetime
    title: str


def load_news_headlines(path: Path) -> list[NewsHeadline]:
    """Read news CSVs from a ZIP archive or a directory and its subdirectories."""
    headlines: list[NewsHeadline] = []
    if path.is_dir():
        for csv_path in path.rglob("*"):
            if csv_path.suffix.lower() == ".csv" and csv_path.is_file():
                with csv_path.open(encoding="utf-8-sig", newline="") as file:
                    headlines.extend(_read_headlines(file))
    else:
        with ZipFile(path) as archive:
            for entry in archive.infolist():
                if not entry.filename.lower().endswith(".csv"):
                    continue
                with TextIOWrapper(archive.open(entry), encoding="utf-8-sig", newline="") as file:
                    headlines.extend(_read_headlines(file))

    headlines.sort(key=lambda headline: (headline.published_at, headline.title))
    return headlines


def _read_headlines(file: TextIO) -> Iterator[NewsHeadline]:
    for row in DictReader(file):
        published_at = datetime.fromisoformat(f"{row['日期'].strip()} {row['时间'].strip()}")
        yield NewsHeadline(published_at, row["标题"].strip())
