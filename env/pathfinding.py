"""Grid A*, space-time A*, and BFS distance-field utilities."""

from heapq import heappush, heappop
import numpy as np

from env.grid import CARDINAL_DELTAS, CellType, Grid
from env.reachability import Coord, reachable_from

# Sentinel value for blocked or unreachable cells in BFS distance fields
UNREACHABLE: int = -1

# Five-action movement deltas for space-time A*: stay + 4 cardinal moves
SPACETIME_DELTAS: tuple[tuple[int, int], ...] = ((0, 0), *CARDINAL_DELTAS)
# Custom co-ordinates for space-time A*
STCoord = tuple[int, int, int]


def _manhattan(a: Coord, b: Coord) -> int:
    """Return Manhattan distance between two cells."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _is_valid_endpoint(grid: Grid, cell: Coord) -> bool:
    """Return True if cell is in bounds and usable as a start or goal."""
    r, c = cell
    if not grid.in_bounds(r, c):
        return False
    return bool(grid.walkable_cells[r, c] or grid.cells[r, c] == int(CellType.ITEM_CELL))


def _reconstruct_path[T: (Coord, STCoord)](came_from: dict[T, T], start: T, goal: T) -> list[Coord]:
    """
    Reconstructs the path by backtracking parent pointers from goal to start and reversing it
    Works for both normal A* and Space-Time A*
    """
    path: list[Coord] = [(goal[0], goal[1])]
    curr = goal
    while curr != start:
        curr = came_from[curr]
        path.append((curr[0], curr[1]))
    path.reverse()
    return path


def astar(grid: Grid, start: Coord, goal: Coord, blocked: set[Coord] | None = None) -> list[Coord] | None:
    """
    Find a shortest 4-connected path from start to goal using A*.

    Walkability rule:
        - start and goal may be any walkable cell OR CellType.ITEM_CELL.
        - All intermediate cells must satisfy grid.walkable_cells[r, c].
        - Blocked cells cannot be entered.

    Returns:
        List of (row, col) coordinates from start to goal inclusive,
        or None if no valid path exists.
    """
    if not _is_valid_endpoint(grid, start) or not _is_valid_endpoint(grid, goal):
        return None

    blocked_set: set[Coord] = blocked if blocked is not None else set()

    if start == goal:
        return None if goal in blocked_set else [start]

    if goal in blocked_set or start in blocked_set:
        return None

    height, width = grid.height, grid.width
    walkable = grid.walkable_cells

    # Priority queue entries: (f_score, h_score, counter, (row, col))
    # f_score = h_score + g_score
    # h_score = manhattan distance to goal (heuristic score)
    # g_score = distance from start (general score)
    # counter = tie-breaker (optional)
    start_h = _manhattan(start, goal)
    counter = 0
    min_heap: list[tuple[int, int, int, Coord]] = [(start_h, start_h, counter, start)]

    g_score: dict[Coord, int] = {start: 0}
    came_from: dict[Coord, Coord] = {}

    while min_heap:
        f_curr, h_curr, _, curr_state = heappop(min_heap)
        g_curr = f_curr - h_curr

        # Lazy deletion: skip stale heap entries superseded by a shorter path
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

            if neighbor != goal and not walkable[nr, nc]:
                continue

            if neighbor in blocked_set:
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


def spacetime_astar(grid: Grid, start: Coord, goal: Coord, reserved_at_tick: set[STCoord] | None = None,
    permanent_reservations: dict[Coord, int] | None = None, blocked: set[Coord] | None = None, start_tick: int = 0,
    max_time: int = 256, goal_hold_ticks: int = 0, dist_heuristic: np.ndarray | None = None) -> list[Coord] | None:
    """
    Find a collision-free space-time path over (row, col, tick) states.

    Enforces the simulation's strict movement physics:
        1. Vertex collision: cannot occupy (nr, nc) at tick t + 1 if reserved.
        2. No swaps & no zero-gap following: moving to (nr, nc) != (r, c)
           during t -> t + 1 requires (nr, nc) to ALSO be unreserved at tick t.
        3. Waiting in place ((r, c) -> (r, c)) only requires (r, c) to be
           unreserved at tick t + 1.

    Args:
        grid: Static warehouse grid.
        start: Starting (row, col) cell (walkable or ITEM_CELL).
        goal: Target (row, col) cell (walkable or ITEM_CELL).
        reserved_at_tick: Set of (row, col, tick) occupied by higher-priority
            agents.
        permanent_reservations: Dict '(row, col) -> tick_from' for cells
            permanently occupied for every t >= tick_from.
        blocked: Optional extra static blocked cells for all ticks.
        start_tick: Initial simulation tick (default 0).
        max_time: Maximum absolute tick allowed (horizon cutoff).
        goal_hold_ticks: Optional number of extra ticks after arrival that
            goal must remain unreserved (useful for dwell intervals).
        dist_heuristic: Optional precomputed BFS distance field to goal
            (from bfs_distance_field) for a tighter admissible heuristic.

    Returns:
        List of (row, col) positions where path[k] is the cell at tick
        start_tick + k, ending upon reaching goal.
        Returns None if no path is found within max_time.
    """
    if not _is_valid_endpoint(grid, start) or not _is_valid_endpoint(grid, goal):
        return None

    if start_tick > max_time:
        return None

    blocked_set: set[Coord] = blocked if blocked is not None else set()
    if goal in blocked_set or start in blocked_set:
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

    def heuristic(r: int, c: int) -> int:
        if dist_heuristic is not None:
            d = int(dist_heuristic[r, c])
            if d >= 0:
                return d
        return abs(r - goal[0]) + abs(c - goal[1])

    # Cannot start on an already-reserved cell at start_tick
    if is_reserved(start[0], start[1], start_tick):
        return None

    height, width = grid.height, grid.width
    walkable = grid.walkable_cells

    # Priority queue entries: (f_score, h_score, counter, (row, col, time))
    # f_score = h_score + g_score
    # h_score = heuristic distance to goal (uses dist_heuristic metric if present else uses manhattan distance)
    # g_score = distance from start (is exactly equal to the current_tick - start_tick)
    # counter = tie-breaker (optional)
    start_state = (start[0], start[1], start_tick)
    start_h = heuristic(start[0], start[1])

    # Every transition costs 1 tick, so g = tick - start_tick is exact per state
    counter = 0
    min_heap: list[tuple[int, int, int, STCoord]] = [(start_h, start_h, counter, start_state)]
    visited: set[STCoord] = {start_state}
    came_from: dict[STCoord, STCoord] = {}

    while min_heap:
        f_curr, h_curr, _, curr_state = heappop(min_heap)
        cr, cc, t_curr = curr_state

        if (cr, cc) == goal and can_hold_goal(t_curr):
            # Reconstruct full (row, col) trajectory indexed by elapsed ticks
            return _reconstruct_path(came_from, start_state, curr_state)

        t_next = t_curr + 1
        if t_next > max_time:
            continue

        g_next = t_next - start_tick

        for dr, dc in SPACETIME_DELTAS:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue

            next_state = (nr, nc, t_next)
            if next_state in visited:
                continue

            is_wait = (dr == 0 and dc == 0)

            if not is_wait:
                neighbor: Coord = (nr, nc)

                if neighbor != goal and neighbor != start and not walkable[nr, nc]:
                    continue

                if neighbor in blocked_set:
                    continue

                # Prune cells known unreachable by a precomputed BFS
                if (dist_heuristic is not None and neighbor != goal and neighbor != start and int(dist_heuristic[nr, nc]) == UNREACHABLE):
                    continue

                # target cell must be free at tick t_curr as well
                # forbids both edge swaps and zero-gap following
                if is_reserved(nr, nc, t_curr):
                    continue

            # Vertex reservation check at t_next (t+1)
            if is_reserved(nr, nc, t_next):
                continue

            h_next = heuristic(nr, nc)
            # Prune states that cannot reach the goal before max_time
            if t_next + h_next + goal_hold_ticks > max_time:
                continue

            visited.add(next_state)
            came_from[next_state] = (cr, cc, t_curr)
            counter += 1
            heappush(min_heap, (g_next + h_next, h_next, counter, next_state))

    return None


def bfs_distance_field(grid: Grid, goal: Coord) -> np.ndarray:
    """
    Compute a 4-connected BFS shortest-distance array from goal.

    Returns:
        np.ndarray of shape (grid.height, grid.width) and dtype np.int32.
        dist[goal] == 0; blocked or unreachable cells have value UNREACHABLE (-1).
    """
    if not _is_valid_endpoint(grid, goal):
        return np.full((grid.height, grid.width), UNREACHABLE, dtype=np.int32)

    gr, gc = goal
    if grid.walkable_cells[gr, gc]:
        walkable = grid.walkable_cells
    else:
        # goal is an ITEM_CELL: allow BFS to start there without modifying
        # the read-only grid array or allowing traversal through other ITEM_CELLs.
        walkable = grid.walkable_cells.copy()
        walkable[gr, gc] = True

    _, distances = reachable_from(walkable, (goal,))
    return distances


def distance_field_with_blocked_cell(grid: Grid, goal: Coord, blocked_cell: Coord) -> np.ndarray:
    """
    Compute a BFS distance field from goal with one extra cell blocked.

    Used by env/blocking.py to measure how much an occupying agent delays
    another agent's shortest path to its goal.
    """
    if not _is_valid_endpoint(grid, goal) or blocked_cell == goal:
        return np.full((grid.height, grid.width), UNREACHABLE, dtype=np.int32)

    walkable = grid.walkable_cells.copy()
    gr, gc = goal
    if not walkable[gr, gc]:
        walkable[gr, gc] = True

    br, bc = blocked_cell
    if grid.in_bounds(br, bc):
        walkable[br, bc] = False

    _, distances = reachable_from(walkable, (goal,))
    return distances
