from collections import defaultdict
from dataclasses import dataclass, replace
from enum import IntEnum
import matplotlib.pyplot as plt
import numpy as np

from env.grid import CellType, Grid
from env.reachability import all_in_reachable, label_components, reachable_from
from pogema import GridConfig, SvgAnimation, pogema_v0  # type: ignore[import-untyped]
from third_party.pogema_generators import maze_generator, warehouse_generator


class Style(IntEnum):
    WAREHOUSE = 0
    MAZE = 1
    RANDOM = 2


@dataclass(eq = False, frozen= True)
class LayoutParams:

    """dataclass consisting of all params that might be needed for building grid of a particular type be it warehouse maze or random"""

    height: int
    width: int
    fov_size: int
    agent_count: int
    holding_cell_count: int
    style: Style
    max_retries: int
    obstacle_density: float
    max_fill: int

    # warehouse layout params
    wall_width: int | None = None
    wall_height: int | None = None
    walls_in_row: int | None = None
    walls_rows: int | None = None
    bottom_gap: int | None = None
    horizontal_gap: int | None = None
    vertical_gap: int| None = None

    # maze specific layout params
    wall_components: int | None = None
    go_straight: float | None = None 

    fill_closed_regions: bool = True    


warehouse_inputs = ("wall_width",
                    "wall_height",
                    "walls_in_row",
                    "walls_rows",
                    "bottom_gap",
                    "horizontal_gap",
                    "vertical_gap"
                    )

maze_inputs = ("wall_components",
               "go_straight")


def is_reachable(
    grid: np.ndarray,
    seeds: np.ndarray,
    cells: np.ndarray,
) -> tuple[bool, np.ndarray]:

    # check if a placed cell is reachable from given random start and end positions for each agent in random layout because maze is blocked off by default and warehouse is always reachable
    reachable_mask, distances = reachable_from(grid == 0, seeds)
    return all_in_reachable(reachable_mask, cells), distances


def get_valid_target_cells(grid: np.ndarray) -> np.ndarray:
    
    """Return `(N, 2)` array of `(row, col)` cells where `grid == 1` and at least one 4-neighbor is `0`."""

    is_wall = grid == 1
    is_free = grid == 0
    h, w = grid.shape

    has_free_neighbor = np.zeros((h, w), dtype=bool)
    has_free_neighbor[:-1, :] |= is_free[1:, :]   # down neighbor is free
    has_free_neighbor[1:, :]  |= is_free[:-1, :]  # up neighbor is free
    has_free_neighbor[:, :-1] |= is_free[:, 1:]   # right neighbor is free
    has_free_neighbor[:, 1:]  |= is_free[:, :-1]  # left neighbor is free

    valid_mask = is_wall & has_free_neighbor
    return np.argwhere(valid_mask)


def place_items(grid, num_agents: int, placement_rng: np.random.Generator)-> np.ndarray | None:
    
    """ place the intermediate target cells or item locations in reachable wall cells by random placement from the valid target cells set """

    # list of valid cell indexes
    valid_cells = get_valid_target_cells(grid)
    if len(valid_cells) < num_agents: 
        return None
    # since we already are deterministically ensured to have all valid cells present we don't need any attempt loop

    # select num_agents random indices from the valid cells list the elements at those indexes become the target cells
    # replace is set as false so that each agent gets a unique target cell and thus reduced collisions
    chosen_cell_indexes = placement_rng.choice(len(valid_cells), size=num_agents, replace=False)
    target_cells = valid_cells[chosen_cell_indexes]

    return target_cells


def plot_grid_with_agent_numbers(
    grid: Grid,
    start_indexes: np.ndarray,
    item_indexes: np.ndarray,
    end_indexes: np.ndarray
) -> None:

    """function to check grid builds correctly and if needed later for verification/validation"""
    
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid.cells, origin="upper")
    ax.set_title(f"Grid {grid.layout_id} ({grid.height}x{grid.width})")
    ax.set_xticks(np.arange(grid.width))
    ax.set_yticks(np.arange(grid.height))

    cell_labels: dict[tuple[int, int], list[str]] = defaultdict(list)

    for coords in (start_indexes, item_indexes, end_indexes):
        if coords is not None:
            for agent_idx, (r, c) in enumerate(coords):
                tag = str(agent_idx)
                key = (int(r), int(c))
                if tag not in cell_labels[key]:
                    cell_labels[key].append(tag)

    for (r, c), tags in cell_labels.items():
        ax.text(
            float(c),
            float(r),
            ",".join(tags),
            ha="center",
            va="center",
            color="white",
            fontsize=8,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="black",
                alpha=0.7,
                edgecolor="none",
            ),
        )

    plt.tight_layout()
    plt.show()

    
def convert_to_grid(grid: np.ndarray, 
                    params: LayoutParams,
                    start_indexes: np.ndarray, 
                    item_indexes:np.ndarray, 
                    end_indexes: np.ndarray, 
                    holding_cell_indexes: np.ndarray):

    """build grid dataclass item from the original default array and all cell lists"""
   
    cell_types = [CellType.HOLDING_CELL,
                 CellType.ITEM_CELL,
                 CellType.END_SPOT]
    
    cells = np.asarray(grid, dtype=np.uint8).copy()

    index_series = [holding_cell_indexes, item_indexes, end_indexes]
   
    for i in range(3):
        for (r,c) in index_series[i]:
            cells[int(r)][int(c)] = int(cell_types[i])

    h,w = cells.shape
    
    grid_config = Grid(height = h, 
                       width = w,
                       cells = cells,
                       fov_size = params.fov_size,
                  )

    return grid_config   
   
    
def _filter_largest_component(grid: np.ndarray, params: LayoutParams) -> np.ndarray | None:
    free_val = 0
    wall_val = 1

    labels, comp_sizes = label_components(grid == free_val)

    if not comp_sizes:
        # retry : no working component exits in the grid
        return None

    # reachable region is defined as the largest 4-connected free component
    # equal-sized largest components are tie-broken by first encounter
    largest_idx = max(range(len(comp_sizes)), key=comp_sizes.__getitem__)
    largest_label = largest_idx + 1
    largest_size = comp_sizes[largest_idx]
    unreachable_count = sum(comp_sizes) - largest_size

    # when params.fill_closed_regions is False and unreachable pockets exist
    # leave those pockets as FREE and skip the params.max_fill check
    if unreachable_count > 0 and params.fill_closed_regions:
        # params.max_fill is the max TOTAL number of unreachable
        # free cells allowed to be walled off across the grid
        # and exceeding it rejects the maze
        if unreachable_count > params.max_fill:
            # retry : max_fill limit exceeded
            return None
        grid[(labels > 0) & (labels != largest_label)] = wall_val

    # "total free cell conditions" is taken strictly as meeting threshold_min_area
    # always check against largest_size since we are only working in it
    threshold_min_area = 3 * params.agent_count + params.holding_cell_count
    if largest_size < threshold_min_area:
        # retry : working area is less than threshold
        return None

    return grid


def build_warehouse(params: LayoutParams, seed: int) -> np.ndarray:

    """function to build a grid in warehouse layout as per the passed params and seed
    seed is taken as input to match maze and random types but is not used in warehouse build"""
    
    if any(getattr(params, field) is None for field in warehouse_inputs):
        raise ValueError("Insufficient params given to build warehouse!!!")

    assert params.wall_width is not None
    assert params.wall_height is not None
    assert params.walls_in_row is not None
    assert params.walls_rows is not None
    assert params.bottom_gap is not None
    assert params.horizontal_gap is not None
    assert params.vertical_gap is not None

    config = warehouse_generator.WarehouseConfig(params.wall_width, params.wall_height, params.walls_in_row,
                                                 params.walls_rows, params.bottom_gap, params.horizontal_gap,
                                                 params.vertical_gap)

    grid = warehouse_generator.generate_warehouse(config)

    # since all points in warehouse are guaranteed to be reachable
    # we can directly start with target and starting spot placements
    # "total free cell conditions" is taken strictly as meeting threshold_min_area from generate_layout
    threshold_min_area = 3 * params.agent_count + params.holding_cell_count
    h, w = grid.shape
    free_cells = h*w - np.count_nonzero(grid)
    if free_cells < threshold_min_area:
        # free_cells are less than threshold
        raise ValueError(
            f"Warehouse free cell count ({free_cells}) is below minimum required ({threshold_min_area})"
        )

    return grid


# returns None on failure so generate_layout's retry loop can try again
def build_maze(params: LayoutParams, seed: int) -> np.ndarray | None:

    """function to build a grid in maze layout as per the passed params and seed"""
    
    if any(getattr(params, field) is None for field in maze_inputs):
        raise ValueError("Insufficient inputs given for building maze")

    assert params.width is not None
    assert params.height is not None
    assert params.obstacle_density is not None
    assert params.wall_components is not None
    assert params.go_straight is not None

    grid = maze_generator.MazeGenerator.generate_maze(params.width, params.height, params.obstacle_density,
                                                      params.wall_components, params.go_straight, seed)

    # component labeling, pocket filling, and area checks to _filter_largest_component
    return _filter_largest_component(grid, params)


def build_random(params: LayoutParams, seed: int) -> np.ndarray | None:

    """function to build a grid in random layout as per the passed params and seed"""

    # random 0/1 obstacle generation and connectivity filtering
    rng = np.random.default_rng(seed)
    probs = rng.random((params.height, params.width))
    grid = (probs < params.obstacle_density).astype(np.uint8)
    return _filter_largest_component(grid, params)


def generate_layout(params: LayoutParams, seed: int, placement_seed: int | None = None)-> tuple[Grid, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    """function to build a grid of specified style and params taking config and seed as input \n
    ***returns*** -> tuple[Grid, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | Runtime Error that no valid grid could be built
    """

    # mapping of style to different layout functions
    #  keyed style_map by Style enum members instead of raw ints
    style_map = {
        Style.WAREHOUSE: build_warehouse, 
        Style.MAZE: build_maze,
        Style.RANDOM: build_random
    }

    # get lower bound of map to verify, if it passes, all pass
    lower_bound = min(params.height, params.width)
    area = params.width * params.height

    # calculate open area ratio/ density
    density = 1 - params.obstacle_density

    # calculate min number of open cells needed (all connected in one of the 4 directions case)
    threshold_min_area = 3*params.agent_count + params.holding_cell_count

    # run checks
    if lower_bound < max(3, params.fov_size//2) or not(0 < density <=1):

        raise ValueError("Invalid arguments please verify the values satisfy all requirements")

    if round(density * area) < threshold_min_area: 
        raise ValueError("Invalid arguments please verify the open area is more than enought to accomodate all agents")

    # validate style via Style(...)
    try:
        style = Style(params.style)
    except ValueError as exc:
        raise ValueError("Invalid arguments please verify the map style value is in range 0 to 2 inclusive") from exc

    # all checks pass build random stream generator and then map and obstacles
    attempt = 0
    placement_seed = placement_seed if placement_seed is not None else seed

    while attempt <= params.max_retries:

        map_ss = np.random.SeedSequence(spawn_key=(seed, 0, attempt))
        map_seed = int(map_ss.generate_state(1, dtype = np.uint32)[0])

        grid = style_map[style](params, map_seed)

        if grid is None:
            attempt+=1
            # attempt failed most likely due to insufficient number of free cells in end
            # reduce obstacle density 
            params = replace(params, obstacle_density=params.obstacle_density*0.9)
            continue

        placement_ss = np.random.SeedSequence(spawn_key=(placement_seed, 1, attempt))
        placement_rng = np.random.default_rng(placement_ss)

        item_indexes  = place_items(grid, params.agent_count, placement_rng)
        
       # if there weren't enough valid cells to make item indexes then retry with new seed 
        if item_indexes is None:
            attempt+=1
            continue
       
        valid_cells = np.argwhere(grid == 0)
        # cached needed_free count to reuse across the capacity check, sampling, and slicing
        needed_free = 2 * params.agent_count + params.holding_cell_count

        if len(valid_cells) < needed_free:
            attempt+=1
            params = replace(params, obstacle_density = params.obstacle_density*0.9)
            continue

        chosen_indices = placement_rng.choice(len(valid_cells), size = needed_free, replace = False)

        chosen_cells = valid_cells[chosen_indices]
        start_indexes = chosen_cells[:params.agent_count]
        end_indexes =   chosen_cells[params.agent_count: params.agent_count*2]
        holding_cell_indexes = chosen_cells[2*params.agent_count:]

        # verify reachability of placed cells from start/holding seeds for Style.RANDOM
        if style == Style.RANDOM:
            seeds = np.vstack([start_indexes, holding_cell_indexes]) if len(holding_cell_indexes) else start_indexes
            placed_cells = np.vstack([start_indexes, end_indexes, holding_cell_indexes])
            ok, _ = is_reachable(grid, seeds, placed_cells)
            if not ok:
                attempt += 1
                continue

        layout =  convert_to_grid(grid, params, start_indexes, item_indexes, end_indexes, holding_cell_indexes)

        plot_grid_with_agent_numbers(layout, start_indexes, item_indexes, end_indexes)

        return (layout, start_indexes, item_indexes, end_indexes, holding_cell_indexes)

    raise RuntimeError("Unable to generate any valid maze or random layout please learn to choose better params")