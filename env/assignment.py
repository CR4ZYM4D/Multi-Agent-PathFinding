"""One-time episode-start task assignment for warehouse agents.

Primary entry point (per team contract):
    assign_tasks_bipartite(raw_grid, start_indexes, tasks, *, unreachable_cost=1e6)
        -> list[int | None]

Also provides matching nearest-greedy and random functions plus the Assigner
strategy wrapper classes (RandomAssigner, NearestGreedyAssigner,
BipartiteMatchingAssigner) so tasks.yaml can switch strategies without
changing callers.

Key guarantees:
    - Strictly side-effect free: never mutates raw_grid, start_indexes, or tasks.
    - Uses 4-connected BFS (env.reachability.reachable_from) on the walkable mask
      for BOTH legs (start -> pick and pick -> drop).
    - Supports rectangular matching (A < T, A == T, A > T), empty inputs,
      out-of-bounds/wall guards, and disconnected pockets.
    - Deterministic tie-breaking: lower Task.urgency first, then lower
      Task.deadline (None loses to any finite value), then lower task index.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from enum import IntEnum
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment

from env.grid import CellType
from env.reachability import Coord, reachable_from

# Imported under TYPE_CHECKING so env/tasks.py can safely import
# assign_tasks_bipartite without triggering a circular import
if TYPE_CHECKING:
    from env.tasks import Task


# Sentinel returned by env.reachability.reachable_from for unreachable cells.
UNREACHABLE: int = -1


class AssignmentMethod(IntEnum):
    """Supported one-time task assignment strategies (configured in tasks.yaml)."""

    RANDOM = 0
    NEAREST_GREEDY = 1
    BIPARTITE_MATCHING = 2


_METHOD_ALIASES: dict[str, AssignmentMethod] = {
    "random": AssignmentMethod.RANDOM,
    "nearest-greedy": AssignmentMethod.NEAREST_GREEDY,
    "nearest_greedy": AssignmentMethod.NEAREST_GREEDY,
    "greedy": AssignmentMethod.NEAREST_GREEDY,
    "bipartite-matching": AssignmentMethod.BIPARTITE_MATCHING,
    "bipartite_matching": AssignmentMethod.BIPARTITE_MATCHING,
    "bipartite": AssignmentMethod.BIPARTITE_MATCHING,
    "hungarian": AssignmentMethod.BIPARTITE_MATCHING,
}


def parse_assignment_method(value: str | int | AssignmentMethod) -> AssignmentMethod:
    """Convert a config string, integer, or enum into an AssignmentMethod."""
    if isinstance(value, AssignmentMethod):
        return value

    # Reject bool explicitly because bool subclasses int in Python.
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            return AssignmentMethod(value)
        except ValueError as exc:
            valid = [f"{m.name.lower()} ({int(m)})" for m in AssignmentMethod]
            raise ValueError(
                f"Unknown assignment method {value!r}. Valid choices: {', '.join(valid)}"
            ) from exc

    if isinstance(value, str):
        key = value.strip().lower()
        if key in _METHOD_ALIASES:
            return _METHOD_ALIASES[key]

    valid_names = sorted(_METHOD_ALIASES.keys())
    raise ValueError(
        f"Unknown assignment method {value!r}. Valid choices: {', '.join(valid_names)}"
    )


def build_walkable_mask(raw_grid: np.ndarray) -> np.ndarray:
    """Build a boolean walkable mask from a 2D raw layout array.

    Walls (CellType.WALL == 1) are blocked (False). All other cells-including
    free space, starts, holding cells, item cells, and drop spots-are walkable.
    Returns a fresh boolean array without mutating raw_grid.
    """
    grid_arr = np.asarray(raw_grid)
    if grid_arr.ndim != 2 or grid_arr.shape[0] == 0 or grid_arr.shape[1] == 0:
        raise ValueError(
            f"Expected raw_grid to be a non-empty 2D array, got shape {grid_arr.shape}."
        )
    return grid_arr != int(CellType.WALL)


def _normalize_start_indexes(start_indexes: np.ndarray | Sequence[Coord]) -> np.ndarray:
    """Validate and view/copy start_indexes as a read-only (A, 2) int array."""
    starts = np.asarray(start_indexes)

    if starts.size == 0:
        if starts.ndim == 1 or (starts.ndim == 2 and starts.shape[1] == 2):
            return np.empty((0, 2), dtype=np.intp)
        raise ValueError(
            f"Expected start_indexes of shape (A, 2), got shape {starts.shape}."
        )

    if starts.ndim != 2 or starts.shape[1] != 2:
        raise ValueError(
            f"Expected start_indexes of shape (A, 2), got shape {starts.shape}."
        )
    if not np.issubdtype(starts.dtype, np.integer):
        raise ValueError(
            f"Expected integer coordinates in start_indexes, got dtype {starts.dtype}."
        )

    return starts


def _is_walkable_coord(
    cell: Sequence[int] | Coord,
    height: int,
    width: int,
    walkable: np.ndarray,
) -> tuple[bool, int, int]:
    """Return (is_valid, row, col) with bounds and wall checks."""
    if len(cell) != 2:
        raise ValueError(f"Expected a 2-element (row, col) coordinate, got {cell!r}.")
    r, c = int(cell[0]), int(cell[1])
    is_valid = 0 <= r < height and 0 <= c < width and bool(walkable[r, c])
    return is_valid, r, c


def _task_priority_key(
    slot_index: int,
    task: Task,
) -> tuple[int, float, int, float, int]:
    """Build a total-order tie-break key for a Task.

    Priority order (smaller key = higher priority):
        1. Explicit urgency beats None; lower urgency wins.
        2. Explicit deadline beats None; lower deadline wins.
        3. Lower slot index in `tasks` for strict determinism.
    """
    urgency = getattr(task, "urgency", None)
    deadline = getattr(task, "deadline", None)

    if urgency is None:
        urgency_missing, urgency_val = 1, 0.0
    else:
        urgency_val = float(urgency)
        if math.isnan(urgency_val):
            raise ValueError(f"Task at slot {slot_index} has NaN urgency.")
        urgency_missing = 0

    if deadline is None:
        deadline_missing, deadline_val = 1, 0.0
    else:
        deadline_val = float(deadline)
        if math.isnan(deadline_val):
            raise ValueError(f"Task at slot {slot_index} has NaN deadline.")
        deadline_missing = 0

    return (urgency_missing, urgency_val, deadline_missing, deadline_val, slot_index)


def _compute_task_priority_ranks(tasks: Sequence[Task]) -> np.ndarray:
    """Return an int64 array ranks of length T in 0..T-1 (0 = highest priority)."""
    n_tasks = len(tasks)
    order = sorted(
        range(n_tasks),
        key = lambda i: _task_priority_key(i, tasks[i]),
    )
    ranks = np.empty(n_tasks, dtype=np.int64)
    for rank, slot_idx in enumerate(order):
        ranks[slot_idx] = rank
    return ranks


def build_task_cost_matrix(
    raw_grid: np.ndarray,
    start_indexes: np.ndarray | Sequence[Coord],
    tasks: Sequence[Task],
    *,
    unreachable_cost: float = 1e6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the (A, T) shortest-path travel-cost matrix and feasibility mask.

    Cost formulation:
        cost[i, j] = dist(start[i], task[j].pick_cell)
                   + dist(task[j].pick_cell, task[j].drop_cell)

    Both distances are exact 4-connected BFS shortest paths on the walkable mask
    (via env.reachability.reachable_from). If either leg is unreachable, out of
    bounds, or on a wall-or if the total cost is >= unreachable_cost-cost[i, j]
    is set to unreachable_cost and valid_mask[i, j] is False.

    Performance note:
        Because 4-connected grid distances are symmetric, running ONE BFS rooted
        at task[j].pick_cell yields BOTH d_pick_drop[j] and d_start_pick[:, j]
        for all agents simultaneously (and identical pick cells share a cached BFS).

    Returns:
        (base_cost, valid_mask):
            - base_cost: float64 array of shape (A, T)
            - valid_mask: bool array of shape (A, T)
    """
    if not math.isfinite(unreachable_cost) or unreachable_cost <= 0.0:
        raise ValueError(
            f"unreachable_cost must be a finite positive float, got {unreachable_cost!r}."
        )

    walkable = build_walkable_mask(raw_grid)
    starts = _normalize_start_indexes(start_indexes)

    height, width = walkable.shape
    n_agents = len(starts)
    n_tasks = len(tasks)

    base_cost = np.full((n_agents, n_tasks), float(unreachable_cost), dtype=np.float64)
    valid_mask = np.zeros((n_agents, n_tasks), dtype=bool)

    if n_agents == 0 or n_tasks == 0:
        return base_cost, valid_mask

    # Pre-check all agent starts once so out-of-bounds or wall starts are guarded
    valid_agent_indices: list[int] = []
    valid_start_rows: list[int] = []
    valid_start_cols: list[int] = []
    for i in range(n_agents):
        ok, sr, sc = _is_walkable_coord(starts[i], height, width, walkable)
        if ok:
            valid_agent_indices.append(i)
            valid_start_rows.append(sr)
            valid_start_cols.append(sc)

    if not valid_agent_indices:
        return base_cost, valid_mask

    agent_idx_arr = np.asarray(valid_agent_indices, dtype=np.intp)
    start_r_arr = np.asarray(valid_start_rows, dtype=np.intp)
    start_c_arr = np.asarray(valid_start_cols, dtype=np.intp)

    # Local cache avoids redundant BFS runs if two tasks share a pick_cell
    bfs_from_pick_cache: dict[Coord, np.ndarray] = {}

    for j, task in enumerate(tasks):
        pick_ok, pr, pc = _is_walkable_coord(task.pick_cell, height, width, walkable)
        drop_ok, dr, dc = _is_walkable_coord(task.drop_cell, height, width, walkable)
        if not pick_ok or not drop_ok:
            # Dead task leg: column j stays unreachable_cost
            continue

        pick_coord: Coord = (pr, pc)
        dist_from_pick = bfs_from_pick_cache.get(pick_coord)
        if dist_from_pick is None:
            _, dist_from_pick = reachable_from(walkable, (pick_coord,))
            bfs_from_pick_cache[pick_coord] = dist_from_pick

        # Check delivery leg first: an unreachable drop_cell invalidates the whole
        # task so it can never be masked by a short start -> pick leg
        d_pick_drop = int(dist_from_pick[dr, dc])
        if d_pick_drop == UNREACHABLE or d_pick_drop < 0:
            continue

        # Vectorized lookup of dist(start[i], pick[j]) for all valid agents
        d_start_pick = dist_from_pick[start_r_arr, start_c_arr]
        reachable_agents = d_start_pick >= 0
        if not np.any(reachable_agents):
            continue

        totals = (d_start_pick[reachable_agents] + d_pick_drop).astype(np.float64)
        within_cap = totals < unreachable_cost
        if not np.any(within_cap):
            continue

        matched_agents = agent_idx_arr[reachable_agents][within_cap]
        base_cost[matched_agents, j] = totals[within_cap]
        valid_mask[matched_agents, j] = True

    return base_cost, valid_mask


def _apply_tiebreak_perturbations(
    base_cost: np.ndarray,
    valid_mask: np.ndarray,
    task_ranks: np.ndarray,
    unreachable_cost: float,
) -> np.ndarray:
    """Add strictly sub-unit deterministic tie-break terms to valid entries

    Lexicographic hierarchy preserved without ever overriding a 1-step integer
    difference in total travel distance:
        1. Minimize total travel distance (and maximize feasible matches).
        2. Prefer selecting tasks with lower priority rank (lower urgency, then
           lower deadline, then lower slot index) - decisive when A < T or when
           not all tasks can be served.
        3. When total distance and selected task ranks still tie (e.g., A == T
           with equal-sum swaps), prefer giving shorter paths to higher-priority
           tasks, provided float64 precision has safe headroom above ULP noise.
    """
    solve_cost = base_cost.copy()
    if not np.any(valid_mask):
        return solve_cost

    n_agents, n_tasks = base_cost.shape
    max_matches = min(n_agents, n_tasks)
    max_valid = float(base_cost[valid_mask].max())

    # Keep total perturbation strictly below both 1.0 (integer distance step)
    # and the gap to unreachable_cost so valid edges never cross the threshold
    headroom = min(1.0, float(unreachable_cost) - max_valid)
    if headroom <= 0.0:
        return solve_cost

    # Level 2: task-selection priority perturbation
    # Sum across at most max_matches pairs is <= max_matches * (T - 1) * eps_rank < 0.25 * headroom
    eps_rank = (0.25 * headroom) / float(max_matches * n_tasks)
    rank_penalty = eps_rank * task_ranks.astype(np.float64)[np.newaxis, :]

    # Level 3: prefer giving higher-priority tasks (larger weight = T - 1 - rank)
    # shorter paths when both total distance and selected task ranks tie
    # Bounded below 0.25 * eps_rank so it can never override a 1-rank difference
    max_leg_sum = float(max_matches * max(1, n_tasks - 1)) * max(1.0, max_valid)
    eps_leg = (0.25 * eps_rank) / max_leg_sum

    # Only include Level 3 if it sits comfortably above float64 rounding noise
    # at the solver's dual-variable scale (~max(unreachable_cost, max_valid))
    dual_scale = max(float(unreachable_cost), max_valid, 1.0)
    min_safe_eps = 1e3 * float(np.finfo(np.float64).eps) * dual_scale

    if eps_leg > min_safe_eps and n_tasks > 1:
        urgency_weight = (n_tasks - 1 - task_ranks).astype(np.float64)[np.newaxis, :]
        leg_penalty = eps_leg * urgency_weight * base_cost
        solve_cost = np.where(
            valid_mask,
            base_cost + rank_penalty + leg_penalty,
            solve_cost,
        )
    else:
        solve_cost = np.where(
            valid_mask,
            base_cost + rank_penalty,
            solve_cost,
        )

    return solve_cost


def assign_tasks_bipartite(
    raw_grid: np.ndarray,
    start_indexes: np.ndarray | Sequence[Coord],
    tasks: Sequence[Task],
    *,
    unreachable_cost: float = 1e6,
) -> list[int | None]:
    """Globally optimal one-time bipartite assignment via linear_sum_assignment

    Args:
        raw_grid: (H, W) base layout array where CellType.WALL (1) is blocked
            and all other cells are walkable.
        start_indexes: (A, 2) array of agent (row, col) start positions,
            defining agent_id = i.
        tasks: Sequence of T Task objects providing pick_cell, drop_cell, and
            optional urgency / deadline fields for tie-breaking.
        unreachable_cost: Finite sentinel/penalty cost for disconnected legs
            (default 1e6). Matched pairs with non-finite cost or base cost >=
            unreachable_cost are dropped to None.

    Returns:
        list[int | None] of length A where assignments[i] == j assigns agent i
        to task slot j (tasks[j]), and None marks unmatched agents (A > T,
        out-of-bounds/wall starts, disconnected starts, or dead task legs).
    """
    starts = _normalize_start_indexes(start_indexes)
    n_agents = len(starts)
    n_tasks = len(tasks)

    # Fast-path empty inputs while still validating raw_grid & unreachable_cost
    build_walkable_mask(raw_grid)
    if not math.isfinite(unreachable_cost) or unreachable_cost <= 0.0:
        raise ValueError(
            f"unreachable_cost must be a finite positive float, got {unreachable_cost!r}."
        )
    if n_agents == 0 or n_tasks == 0:
        return [None] * n_agents

    base_cost, valid_mask = build_task_cost_matrix(
        raw_grid,
        starts,
        tasks,
        unreachable_cost=unreachable_cost,
    )

    assignments: list[int | None] = [None] * n_agents
    if not np.any(valid_mask):
        return assignments

    task_ranks = _compute_task_priority_ranks(tasks)
    solve_cost = _apply_tiebreak_perturbations(
        base_cost,
        valid_mask,
        task_ranks,
        unreachable_cost,
    )

    row_ind, col_ind = linear_sum_assignment(solve_cost)

    for r, c in zip(row_ind, col_ind):
        i, j = int(r), int(c)
        cost_ij = float(base_cost[i, j])
        if valid_mask[i, j] and math.isfinite(cost_ij) and cost_ij < unreachable_cost:
            # Swap to tasks[j].task_id here if downstream expects Task.task_id
            # instead of the 0-based slot index j
            assignments[i] = j

    return assignments


def assign_tasks_nearest_greedy(
    raw_grid: np.ndarray,
    start_indexes: np.ndarray | Sequence[Coord],
    tasks: Sequence[Task],
    *,
    unreachable_cost: float = 1e6,
) -> list[int | None]:
    """Global-minimum greedy assignment using the same cost & tie-break rules.

    Sorts all reachable (agent, task) pairs by ascending
    (travel_cost, task_priority_rank, agent_index, task_index) and commits
    the cheapest available pair whose agent and task are both unassigned.
    """
    starts = _normalize_start_indexes(start_indexes)
    n_agents = len(starts)
    n_tasks = len(tasks)

    build_walkable_mask(raw_grid)
    if not math.isfinite(unreachable_cost) or unreachable_cost <= 0.0:
        raise ValueError(
            f"unreachable_cost must be a finite positive float, got {unreachable_cost!r}."
        )
    if n_agents == 0 or n_tasks == 0:
        return [None] * n_agents

    base_cost, valid_mask = build_task_cost_matrix(
        raw_grid,
        starts,
        tasks,
        unreachable_cost=unreachable_cost,
    )

    assignments: list[int | None] = [None] * n_agents
    if not np.any(valid_mask):
        return assignments

    task_ranks = _compute_task_priority_ranks(tasks)

    # Gather all feasible edges: (distance, priority_rank, agent_idx, task_idx)
    valid_rows, valid_cols = np.nonzero(valid_mask)
    candidates: list[tuple[float, int, int, int]] = [
        (float(base_cost[int(i), int(j)]), int(task_ranks[int(j)]), int(i), int(j))
        for i, j in zip(valid_rows, valid_cols)
    ]
    candidates.sort()

    used_agent = [False] * n_agents
    used_task = [False] * n_tasks
    matched_count = 0
    max_matches = min(n_agents, n_tasks)

    for _, _, i, j in candidates:
        if used_agent[i] or used_task[j]:
            continue
        used_agent[i] = True
        used_task[j] = True
        assignments[i] = j
        matched_count += 1
        if matched_count == max_matches:
            break

    return assignments


def assign_tasks_random(
    raw_grid: np.ndarray,
    start_indexes: np.ndarray | Sequence[Coord],
    tasks: Sequence[Task],
    *,
    rng: np.random.Generator | None = None,
    unreachable_cost: float = 1e6,
) -> list[int | None]:
    """Random feasible one-to-one assignment respecting reachability on both legs.

    Agents are visited in a random permutation and each is matched uniformly at
    random to one of its still-unassigned reachable tasks (or None if none exist).
    """
    starts = _normalize_start_indexes(start_indexes)
    n_agents = len(starts)
    n_tasks = len(tasks)

    build_walkable_mask(raw_grid)
    if not math.isfinite(unreachable_cost) or unreachable_cost <= 0.0:
        raise ValueError(
            f"unreachable_cost must be a finite positive float, got {unreachable_cost!r}."
        )
    if n_agents == 0 or n_tasks == 0:
        return [None] * n_agents

    _, valid_mask = build_task_cost_matrix(
        raw_grid,
        starts,
        tasks,
        unreachable_cost=unreachable_cost,
    )

    assignments: list[int | None] = [None] * n_agents
    if not np.any(valid_mask):
        return assignments

    generator = rng if rng is not None else np.random.default_rng()
    agent_order = generator.permutation(n_agents)
    available_tasks = np.ones(n_tasks, dtype=bool)

    for i_raw in agent_order:
        i = int(i_raw)
        feasible_slots = np.flatnonzero(valid_mask[i] & available_tasks)
        if feasible_slots.size == 0:
            continue
        chosen = int(feasible_slots[int(generator.integers(feasible_slots.size))])
        assignments[i] = chosen
        available_tasks[chosen] = False

    return assignments


def compute_assignment_cost(
    raw_grid: np.ndarray,
    start_indexes: np.ndarray | Sequence[Coord],
    tasks: Sequence[Task],
    assignments: Sequence[int | None],
    *,
    unreachable_cost: float = 1e6,
) -> float:
    """Compute the sum of two-leg travel costs for all non-None matched pairs.

    Useful in unit tests (verifying optimality against brute force) and metrics.
    Raises ValueError if an assignment violates uniqueness or points to an
    unreachable/invalid leg.
    """
    starts = _normalize_start_indexes(start_indexes)
    if len(assignments) != len(starts):
        raise ValueError(
            f"Expected assignments of length {len(starts)}, got {len(assignments)}."
        )

    base_cost, valid_mask = build_task_cost_matrix(
        raw_grid,
        starts,
        tasks,
        unreachable_cost=unreachable_cost,
    )

    seen_tasks: set[int] = set()
    total = 0.0
    n_tasks = len(tasks)

    for i, slot in enumerate(assignments):
        if slot is None:
            continue
        if not isinstance(slot, (int, np.integer)) or isinstance(slot, bool):
            raise ValueError(f"Invalid task slot {slot!r} for agent {i}.")
        j = int(slot)
        if not (0 <= j < n_tasks):
            raise ValueError(f"Task slot {j} out of range [0, {n_tasks}).")
        if j in seen_tasks:
            raise ValueError(f"Task slot {j} is assigned to more than one agent.")
        if not valid_mask[i, j]:
            raise ValueError(
                f"Assigned pair (agent={i}, task_slot={j}) is unreachable or exceeds " +
                f"unreachable_cost ({unreachable_cost})."
            )
        seen_tasks.add(j)
        total += float(base_cost[i, j])

    return total


class Assigner(ABC):
    """Strategy interface matching the design doc's configurable assignment hook."""

    @abstractmethod
    def assign(
        self,
        raw_grid: np.ndarray,
        start_indexes: np.ndarray | Sequence[Coord],
        tasks: Sequence[Task],
        *,
        rng: np.random.Generator | None = None,
        unreachable_cost: float = 1e6,
    ) -> list[int | None]:
        """Return a length-A list mapping agent i -> task slot j (or None)."""


class RandomAssigner(Assigner):
    """Wrapper around assign_tasks_random."""

    def assign(
        self,
        raw_grid: np.ndarray,
        start_indexes: np.ndarray | Sequence[Coord],
        tasks: Sequence[Task],
        *,
        rng: np.random.Generator | None = None,
        unreachable_cost: float = 1e6,
    ) -> list[int | None]:
        return assign_tasks_random(
            raw_grid,
            start_indexes,
            tasks,
            rng=rng,
            unreachable_cost=unreachable_cost,
        )


class NearestGreedyAssigner(Assigner):
    """Wrapper around assign_tasks_nearest_greedy."""

    def assign(
        self,
        raw_grid: np.ndarray,
        start_indexes: np.ndarray | Sequence[Coord],
        tasks: Sequence[Task],
        *,
        rng: np.random.Generator | None = None,
        unreachable_cost: float = 1e6,
    ) -> list[int | None]:
        return assign_tasks_nearest_greedy(
            raw_grid,
            start_indexes,
            tasks,
            unreachable_cost=unreachable_cost,
        )


class BipartiteMatchingAssigner(Assigner):
    """Wrapper around assign_tasks_bipartite."""

    def assign(
        self,
        raw_grid: np.ndarray,
        start_indexes: np.ndarray | Sequence[Coord],
        tasks: Sequence[Task],
        *,
        rng: np.random.Generator | None = None,
        unreachable_cost: float = 1e6,
    ) -> list[int | None]:
        return assign_tasks_bipartite(
            raw_grid,
            start_indexes,
            tasks,
            unreachable_cost=unreachable_cost,
        )


ASSIGNER_REGISTRY: dict[AssignmentMethod, type[Assigner]] = {
    AssignmentMethod.RANDOM: RandomAssigner,
    AssignmentMethod.NEAREST_GREEDY: NearestGreedyAssigner,
    AssignmentMethod.BIPARTITE_MATCHING: BipartiteMatchingAssigner,
}


def create_assigner(method: str | int | AssignmentMethod) -> Assigner:
    """Factory that builds an Assigner from a tasks.yaml string, int, or enum."""
    parsed = parse_assignment_method(method)
    return ASSIGNER_REGISTRY[parsed]()
