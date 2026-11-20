from dataclasses import dataclass, field
from enum import IntEnum
import json
from pathlib import Path
import numpy as np


class CellType(IntEnum):
    FREE = 0
    WALL = 1
    
    PICK_STATION = 2
    DROP_POINT = 3
    END_SPOT = 4
    HOLDING_CELL = 5


OBSTACLE_TYPES = frozenset({CellType.WALL, CellType.SHELF})
WALKABLE_TYPES = frozenset({
    CellType.FREE,
    CellType.PICK_STATION,
    CellType.DROP_POINT,
    CellType.END_SPOT,
    CellType.HOLDING_CELL,
})


CARDINAL_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)


@dataclass
class Grid:
    """Static warehouse grid backed by a compact integer NumPy array.

    Coordinates are (row, col) with origin (0, 0) at top-left.
    """

    height: int
    width: int
    cells: np.ndarray
    fov_size: int = 11
    special_cells: dict[CellType, list[tuple[int, int]]] = field(init=False)
    padded_cells: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.cells = np.asarray(self.cells, dtype=np.uint8)
        if self.cells.shape != (self.height, self.width):
            raise ValueError(
                f"Expected cells shape {(self.height, self.width)}, got {self.cells.shape}"
            )
        if self.fov_size % 2 == 0 or self.fov_size < 1:
            raise ValueError(f"fov_size must be a positive odd integer, got {self.fov_size}")
        self.rebuild_caches()

    @property
    def pad_width(self) -> int:
        return self.fov_size // 2

    def rebuild_caches(self) -> None:
        """Rebuild special-cell lists and the obstacle-padded array."""
        special_types = (
            CellType.PICK_STATION,
            CellType.DROP_POINT,
            CellType.END_SPOT,
            CellType.HOLDING_CELL,
        )
        self.special_cells = {
            cell_type: [
                (int(r), int(c))
                for r, c in np.argwhere(self.cells == int(cell_type))
            ]
            for cell_type in special_types
        }

        pad = self.pad_width
        self.padded_cells = np.pad(
            self.cells,
            pad_width=pad,
            mode="constant",
            constant_values=int(CellType.WALL),
        )

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def is_walkable(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return False
        return int(self.cells[row, col]) in WALKABLE_TYPES

    def is_obstacle(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return True
        return int(self.cells[row, col]) in OBSTACLE_TYPES

    def get_neighbors(self, row: int, col: int, walkable_only: bool = False) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        for dr, dc in CARDINAL_DELTAS:
            nr, nc = row + dr, col + dc
            if not self.in_bounds(nr, nc):
                continue
            if walkable_only and not self.is_walkable(nr, nc):
                continue
            result.append((nr, nc))
        return result

    def get_special_cells(self, cell_type: CellType) -> list[tuple[int, int]]:
        return list(self.special_cells.get(cell_type, ()))

    def get_fov_slice(self, row: int, col: int) -> np.ndarray:
        """Return an (fov_size, fov_size) window centered on (row, col)."""
        pad = self.pad_width
        pr, pc = row + pad, col + pad
        return self.padded_cells[pr - pad : pr + pad + 1, pc - pad : pc + pad + 1]

    def to_dict(self) -> dict:
        return {
            "height": self.height,
            "width": self.width,
            "fov_size": self.fov_size,
            "cells": self.cells.tolist()
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Grid":
        return cls(
            height=int(data["height"]),
            width=int(data["width"]),
            cells=np.array(data["cells"], dtype=np.uint8),
            fov_size=int(data.get("fov_size", 11)),
        )

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "Grid":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)