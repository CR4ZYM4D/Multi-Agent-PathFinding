from dataclasses import dataclass
from enum import IntEnum
import numpy as np
from third_party.pogema_generators import maze_generator, warehouse_generator
from pogema import pogema_v0, GridConfig, SvgAnimation # type: ignore[import-untyped]
from env.grid import Grid

class Style(IntEnum):
    WAREHOUSE = 0
    MAZE = 1
    RANDOM = 2

@dataclass(eq = False, frozen= True)
class LayoutParams:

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

def is_reachable():
    pass

def convert_to_grid():
    pass

def build_warehouse(params: LayoutParams, seed: int):
    
    if any(getattr(params, field) is None for field in warehouse_inputs):
        raise ValueError("Insufficient params given to build warehouse!!!")

    assert params.wall_width is not None
    assert params.wall_height is not None
    assert params.walls_in_row is not None
    assert params.walls_rows is not None
    assert params.bottom_gap is not None
    assert params.horizontal_gap is not None
    assert params.vertical_gap is not None

    config = warehouse_generator.WarehouseConfig(params.wall_width, params.wall_height, params.walls_in_row, params.walls_rows, params.bottom_gap, params.horizontal_gap, params.vertical_gap)

    grid = warehouse_generator.generate_warehouse(config)

    # since all points in warehouse are guaranteed to be reachable
    # we can directly start with target and starting spot placements

    # check if free cell count satisfies the total free cell conditions (TBD: Awasthi) 

def build_maze(params: LayoutParams, seed: int):

    if any(getattr(params, field) is None for field in maze_inputs):
        raise ValueError("Insufficient inputs given for building maze")

    assert params.width is not None
    assert params.height is not None
    assert params.obstacle_density is not None
    assert params.wall_components is not None
    assert params.go_straight is not None

    grid = maze_generator.MazeGenerator.generate_maze(params.width, params.height, params.obstacle_density, params.wall_components, params.go_straight, seed)

    # fill off any area which is unreachable and check if free cell count satisfies the total free cell conditions (TBD: Awasthi)

def build_random(params: LayoutParams, seed: int):
    pass


def generate_layout(params: LayoutParams, seed: int, placement_seed: int | None = None):

    # mapping of style to different layout functions
    style_map = {
        0: build_warehouse, 
        1: build_maze,
        2: build_random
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


    if params.style not in Style:
        raise ValueError("Invalid arguments please verify the map style value is in range 0 to 2 inclusive")

    # all checks pass build random stream generator and then map and obstacles
    attempt = 0
    while attempt <= params.max_retries:

        map_ss = np.random.SeedSequence(spawn_key=(seed, 0, attempt))
        map_seed = int(map_ss.generate_state(1, dtype = np.uint32)[0])

        grid = style_map[params.style](params, map_seed)

        placement_seed = placement_seed if placement_seed is not None else seed
        placement_ss = np.random.SeedSequence(spawn_key=(placement_seed, 1, attempt))

