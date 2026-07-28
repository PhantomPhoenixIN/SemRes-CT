from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset


class JsonlTranslationDataset(Dataset):
    def __init__(self, path: Path, split: str, direction: str | None = None) -> None:
        self.rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("split") != split:
                    continue
                if direction and row.get("translation_direction") != direction:
                    continue
                self.rows.append(row)
        if not self.rows:
            raise ValueError(f"No examples for split={split!r}, direction={direction!r} in {path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]

