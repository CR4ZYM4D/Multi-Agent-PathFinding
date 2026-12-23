from dataclasses import dataclass, field
from enum import IntEnum
import json
from pathlib import Path
import numpy as np
import hashlib
import matplotlib.pyplot as plt

class CellType(IntEnum):
    FREE = 0
    WALL = 1
    ITEM_CELL = 2 
    DROP_SPOT = 3
    START_END_SPOT = 4
    HOLDING_CELL = 5


WALKABLE_TYPES = frozenset({
    CellType.FREE,
    CellType.START_END_SPOT,
    CellType.HOLDING_CELL,
    CellType.ITEM_CELL, 
    CellType.DROP_SPOT
})

def walkable_mask(cells: np.ndarray) -> np.ndarray:
    return np.isin(cells, list(WALKABLE_TYPES))

CARDINAL_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)


@dataclass(eq=False)
class Grid:
    """Static warehouse grid backed by a compact integer NumPy array.

    Coordinates are (row, col) with origin (0, 0) at top-left.
    """
    # dimensions
    height: int
    width: int

    #cell grid arrays
    cells: np.ndarray
    special_cells: dict[CellType, list[tuple[int, int]]] = field(init=False)
    walkable_cells: np.ndarray = field(init = False)
    blocked_cells: np.ndarray = field(init = False)
    padded_cells: np.ndarray = field(init=False)
    padded_walkable_cells: np.ndarray = field(init = False)
    padded_blocked_cells: np.ndarray = field(init = False)
    
    # fov size of agents
    fov_size: int = 11

    # layout id for map and target hashing
    layout_id: str = field(init = False, repr = False)
    topo_id: str = field(init = False, repr = False)

    def __post_init__(self) -> None:

        # cast to np array and verify shape
        self.cells = np.asarray(self.cells, dtype=np.uint8)
        if self.cells.shape != (self.height, self.width):
            raise ValueError(
                f"Expected cells shape {(self.height, self.width)}, got {self.cells.shape}"
            )

        # shape matches, lock the grid for the episode and hash it
        cell_copy = np.copy(self.cells)
        cell_copy.setflags(write = False)
        self.cells = cell_copy

        self.layout_id = hashlib.blake2b(self.cells.tobytes() + f"{self.height}x{self.width}".encode(), digest_size=8).hexdigest()


        # verify fov size and rebuild mask grids
        if self.fov_size % 2 == 0 or self.fov_size < 1:
            raise ValueError(f"fov_size must be a positive odd integer, got {self.fov_size}")
        self.rebuild_caches()

        self.topo_id = hashlib.blake2b(self.walkable_cells.tobytes() + f"{self.height}x{self.width}".encode(), digest_size=8).hexdigest()

    @property
    def pad_width(self) -> int:
        return self.fov_size // 2

    def rebuild_caches(self) -> None:
        """Rebuild special-cell lists and the obstacle-padded array."""
        special_types = (
            CellType.START_END_SPOT,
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

        self.padded_cells.setflags(write=False)

        self.padded_walkable_cells = walkable_mask(self.padded_cells)
        self.walkable_cells = walkable_mask(self.cells)
        self.blocked_cells = np.logical_not(self.walkable_cells)
        self.padded_blocked_cells = np.logical_not(self.padded_walkable_cells)

        self.padded_walkable_cells.setflags(write=False)
        self.walkable_cells.setflags(write=False)

        self.padded_blocked_cells.setflags(write=False)
        self.blocked_cells.setflags(write=False)


    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.height and 0 <= col < self.width

    def is_walkable(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return False
        return bool(self.walkable_cells[row, col])

    def is_obstacle(self, row: int, col: int) -> bool:
        if not self.in_bounds(row, col):
            return True
        return bool(self.blocked_cells[row, col])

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

    def get_fov_slice_typed(self, row: int, col: int) -> np.ndarray:
        """Return an (fov_size, fov_size) of the typed window centered on (row, col)."""
        if not self.in_bounds(row, col):
            raise ValueError("invalid coordinates entered")
        pad = self.pad_width
        pr, pc = row + pad, col + pad
        return self.padded_cells[pr - pad : pr + pad + 1, pc - pad : pc + pad + 1]

    def get_fov_slice_obstacle(self, row: int, col: int) -> np.ndarray:
        """Return an (fov_size, fov_size) of the masked window (cell blocked = True) centered on (row, col)."""
        if not self.in_bounds(row, col):
            raise ValueError("invalid coordinates entered")        
        pad = self.pad_width
        pr, pc = row + pad, col + pad
        return self.padded_blocked_cells[pr - pad : pr + pad + 1, pc - pad : pc + pad + 1]


    def to_dict(self) -> dict:
        return {
            "height": self.height,
            "width": self.width,
            "cells": self.cells.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict, fov_size: int = 11) -> "Grid":
        return cls(
            height=int(data["height"]),
            width=int(data["width"]),
            cells=np.array(data["cells"], dtype=np.uint8),
            fov_size=fov_size,
        )

    @classmethod
    def load_json(cls, path: str | Path, fov_size: int = 11) -> "Grid":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, fov_size=fov_size)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
