"""4-connected reachability utilities for grid layouts."""
import numpy as np
from collections import deque
from collections.abc import Iterable, Sequence

CARDINAL_DELTAS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)

Coord = tuple[int, int]

_CACHE: dict[str, tuple[np.ndarray, list[int]]] = {}


def label_components(walkable: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Label 4-connected components of a boolean walkable array; return (labels, sizes)."""
    mask = np.asarray(walkable, dtype=bool)
    height, width = mask.shape

    labels = np.zeros((height, width), dtype=np.int32)
    comp_sizes: list[int] = []
    label_id = 0

    for r in range(height):
        for c in range(width):
            if not mask[r, c] or labels[r, c] != 0:
                continue
            label_id += 1
            labels[r, c] = label_id
            queue: deque[Coord] = deque([(r, c)])
            size = 0
            while queue:
                cr, cc = queue.popleft()
                size += 1
                for dr, dc in CARDINAL_DELTAS:
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < height and 0 <= nc < width and mask[nr, nc] and labels[nr, nc] == 0:
                            labels[nr, nc] = label_id
                            queue.append((nr, nc))
            comp_sizes.append(size)

    return labels, comp_sizes


def reachable_from(
    walkable: np.ndarray,
    seeds: Iterable[Sequence[int] | Coord],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (reachable_mask, distances) via BFS from seed cells."""
    mask = np.asarray(walkable, dtype=bool)
    height, width = mask.shape
    dist = np.full((height, width), -1, dtype=np.int32)
    queue: deque[Coord] = deque()

    for cell in seeds:
        r, c = int(cell[0]), int(cell[1])
        if 0 <= r < height and 0 <= c < width and mask[r, c] and dist[r, c] == -1:
            dist[r, c] = 0
            queue.append((r, c))

    while queue:
        cr, cc = queue.popleft()
        nd = dist[cr, cc] + 1
        for dr, dc in CARDINAL_DELTAS:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < height and 0 <= nc < width and mask[nr, nc] and dist[nr, nc] == -1:
                    dist[nr, nc] = nd
                    queue.append((nr, nc))

    return dist >= 0, dist


def dominant_component(labels: np.ndarray, zone_mask: np.ndarray) -> int:
    """Return the component label containing the most cells of zone_mask."""
    lbl = np.asarray(labels, dtype=np.int32)
    zone = np.asarray(zone_mask, dtype=bool)
    zone_labels = lbl[zone & (lbl > 0)]
    if zone_labels.size == 0:
        return 0
    counts = np.bincount(zone_labels)
    counts[0] = 0
    best = int(np.argmax(counts))
    return best if counts[best] > 0 else 0


def all_in_reachable(
    reachable_mask: np.ndarray,
    cells: Iterable[Sequence[int] | Coord],
) -> bool:
    """Return True if all cells lie inside reachable_mask."""
    mask = np.asarray(reachable_mask, dtype=bool)
    height, width = mask.shape
    for cell in cells:
        r, c = int(cell[0]), int(cell[1])
        if not (0 <= r < height and 0 <= c < width) or not mask[r, c]:
            return False
    return True


def cached_components(
    topology_id: str,
    walkable: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Return cached (labels, sizes) for topology_id."""
    cached = _CACHE.get(topology_id)
    if cached is None:
        cached = label_components(walkable)
        _CACHE[topology_id] = cached
    return cached