from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    metrics_csv: Path


def make_run_dir(root: str = "runs") -> RunPaths:
    ts = time.strftime("%Y%m%d-%H%M%S")
    run_dir = Path(root) / ts
    run_dir.mkdir(parents=True, exist_ok=False)
    metrics_csv = run_dir / "metrics.csv"
    return RunPaths(run_dir=run_dir, metrics_csv=metrics_csv)


class CSVLogger:
    def __init__(self, path: os.PathLike[str] | str) -> None:
        self.path = Path(path)
        self._f = self.path.open("w", newline="")
        self._writer: Optional[csv.DictWriter] = None

    def log(self, row: Dict[str, Any]) -> None:
        if self._writer is None:
            self._writer = csv.DictWriter(self._f, fieldnames=list(row.keys()))
            self._writer.writeheader()
        self._writer.writerow(row)
        self._f.flush()

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

