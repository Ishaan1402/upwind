"""Frozen benchmark cases: one live evidence packet and first answer per ZIP."""

import gzip
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

DATA = Path(__file__).with_name("data")
DEFAULT_CASES = DATA / "live-20261218.jsonl.gz"


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    if not path.exists():
        return []
    with opener(path, "rt") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt") as fp:
        for row in rows:
            fp.write(json.dumps(row, sort_keys=True) + "\n")


def append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fp:
        fp.write(json.dumps(row, sort_keys=True) + "\n")
        fp.flush()


def load_cases(path: Path = DEFAULT_CASES, usable_only: bool = True) -> List[Dict[str, Any]]:
    rows = read_jsonl(path)
    if usable_only:
        rows = [r for r in rows if r.get("ok") and r.get("packet")]
    return rows
