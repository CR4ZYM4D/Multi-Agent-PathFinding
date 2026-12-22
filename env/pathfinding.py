"""Grid A*, space-time A*, and BFS distance-field utilities."""

from heapq import heappop, heappush
import numpy as np

from env.grid import CARDINAL_DELTAS, Grid
from env.reachability import Coord, reachable_from

# Sentinel value for blocked or unreachable cells in BFS distance fields
UNREACHABLE: int = -1

# Five-action movement deltas for space-time A*: stay + 4 cardinal moves
SPACETIME_DELTAS: tuple[tuple[int, int], ...] = ((0, 0), *CARDINAL_DELTAS)
# Coordinate in space-time: (row, col, tick)
STCoord = tuple[int, int, int]


def _manhattan(a: Coord, b: Coord) -> int:
    """Return Manhattan distance between two cells."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _is_valid_endpoint(grid: Grid, cell: Coord) -> bool:
    """Return True if cell is in bounds and walkable."""
    r, c = cell
    return grid.in_bounds(r, c) and bool(grid.walkable_cells[r, c])


def _reconstruct_path[T: (Coord, STCoord)](came_from: dict[T, T], start: T, goal: T) -> list[Coord]:
    """Reconstruct (row, col) coordinates from start to goal inclusive."""
    path: list[Coord] = [(goal[0], goal[1])]
    curr = goal
    while curr != start:
        curr = came_from[curr]
        path.append((curr[0], curr[1]))
    path.reverse()
    return path


def astar(
    grid: Grid,
    start: Coord,
    goal: Coord,
    blocked: set[Coord] | None = None,
) -> list[Coord] | None:
    """Find a shortest 4-connected path from start to goal using A*."""
    if not _is_valid_endpoint(grid, start) or not _is_valid_endpoint(grid, goal):
        return None

    blocked_set: set[Coord] = blocked if blocked is not None else set()
    if start in blocked_set or goal in blocked_set:
        return None

    if start == goal:
        return [start]

    height, width = grid.height, grid.width
    walkable = grid.walkable_cells

    start_h = _manhattan(start, goal)
    counter = 0
    min_heap: list[tuple[int, int, int, Coord]] = [(start_h, start_h, counter, start)]

    g_score: dict[Coord, int] = {start: 0}
    came_from: dict[Coord, Coord] = {}

    while min_heap:
        f_curr, h_curr, _, curr_state = heappop(min_heap)
        g_curr = f_curr - h_curr

        if g_curr != g_score[curr_state]:
            continue

        if curr_state == goal:
            return _reconstruct_path(came_from, start, goal)

        cr, cc = curr_state
        g_next = g_curr + 1

        for dr, dc in CARDINAL_DELTAS:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue

            neighbor: Coord = (nr, nc)
            if not walkable[nr, nc] or neighbor in blocked_set:
                continue

            prev_g = g_score.get(neighbor)
            if prev_g is not None and g_next >= prev_g:
                continue

            g_score[neighbor] = g_next
            came_from[neighbor] = curr_state
            h_next = _manhattan(neighbor, goal)
            counter += 1
            heappush(min_heap, (g_next + h_next, h_next, counter, neighbor))

    return None


def spacetime_astar(
    grid: Grid,
    start: Coord,
    goal: Coord,
    reserved_at_tick: set[STCoord] | None = None,
    permanent_reservations: dict[Coord, int] | None = None,
    blocked: set[Coord] | None = None,
    start_tick: int = 0,
    max_time: int = 256,
    goal_hold_ticks: int = 0,
    dist_heuristic: np.ndarray | None = None,
) -> list[Coord] | None:
    """Find a collision-free space-time path over (row, col, tick) states."""
    if not _is_valid_endpoint(grid, start) or not _is_valid_endpoint(grid, goal):
        return None

    if start_tick > max_time or goal_hold_ticks < 0:
        return None

    blocked_set: set[Coord] = blocked if blocked is not None else set()
    if start in blocked_set or goal in blocked_set:
        return None

    reserved_set: set[STCoord] = reserved_at_tick if reserved_at_tick is not None else set()
    perm_res: dict[Coord, int] = permanent_reservations if permanent_reservations is not None else {}

    def is_reserved(r: int, c: int, t: int) -> bool:
        if (r, c, t) in reserved_set:
            return True
        perm_start = perm_res.get((r, c))
        return perm_start is not None and t >= perm_start

    def can_hold_goal(arrival_tick: int) -> bool:
        if arrival_tick + goal_hold_ticks > max_time:
            return False
        gr, gc = goal
        for dt in range(1, goal_hold_ticks + 1):
            if is_reserved(gr, gc, arrival_tick + dt):
                return False
        return True

    def heuristic(r: int, c: int) -> int | None:
        if dist_heuristic is not None:
            d = int(dist_heuristic[r, c])
            if d == UNREACHABLE:
                return None
            return d
        return abs(r - goal[0]) + abs(c - goal[1])

    if is_reserved(start[0], start[1], start_tick):
        return None

    start_h = heuristic(start[0], start[1])
    if start_h is None:
        return None

    height, width = grid.height, grid.width
    walkable = grid.walkable_cells

    start_state: STCoord = (start[0], start[1], start_tick)
    counter = 0
    min_heap: list[tuple[int, int, int, STCoord]] = [(start_h, start_h, counter, start_state)]
    visited: set[STCoord] = {start_state}
    came_from: dict[STCoord, STCoord] = {}

    while min_heap:
        _, _, _, curr_state = heappop(min_heap)
        cr, cc, t_curr = curr_state

        if (cr, cc) == goal and can_hold_goal(t_curr):
            return _reconstruct_path(came_from, start_state, curr_state)

        t_next = t_curr + 1
        if t_next > max_time:
            continue

        g_next = t_next - start_tick

        for dr, dc in SPACETIME_DELTAS:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue

            neighbor: Coord = (nr, nc)
            if neighbor in blocked_set:
                continue

            next_state: STCoord = (nr, nc, t_next)
            if next_state in visited:
                continue

            is_wait = dr == 0 and dc == 0
            if not is_wait:
                if not walkable[nr, nc]:
                    continue
                # Forbids both swaps and zero-gap following
                if is_reserved(nr, nc, t_curr):
                    continue

            if is_reserved(nr, nc, t_next):
                continue

            h_next = heuristic(nr, nc)
            if h_next is None:
                continue

            if t_next + h_next + goal_hold_ticks > max_time:
                continue

            visited.add(next_state)
            came_from[next_state] = (cr, cc, t_curr)
            counter += 1
            heappush(min_heap, (g_next + h_next, h_next, counter, next_state))

    return None


def bfs_distance_field(grid: Grid, goal: Coord) -> np.ndarray:
    """Compute a 4-connected BFS shortest-distance array from goal."""
    if not _is_valid_endpoint(grid, goal):
        return np.full((grid.height, grid.width), UNREACHABLE, dtype=np.int32)

    _, distances = reachable_from(grid.walkable_cells, (goal,))
    return np.asarray(distances, dtype=np.int32)


def distance_field_with_blocked_cell(grid: Grid, goal: Coord, blocked_cell: Coord) -> np.ndarray:
    """Compute a BFS distance field from goal with one extra cell blocked."""
    if not _is_valid_endpoint(grid, goal) or blocked_cell == goal:
        return np.full((grid.height, grid.width), UNREACHABLE, dtype=np.int32)

    walkable = grid.walkable_cells.copy()
    br, bc = blocked_cell
    if grid.in_bounds(br, bc):
        walkable[br, bc] = False

    _, distances = reachable_from(walkable, (goal,))
    return np.asarray(distances, dtype=np.int32)