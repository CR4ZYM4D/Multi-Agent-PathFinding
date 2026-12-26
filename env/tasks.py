from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from env.assignment import assign_tasks_bipartite
from env.entities import Agent
from env.grid import CARDINAL_DELTAS, CellType
from env.layout_generator import LayoutParams
from env.reachability import Coord


class TaskStatus(IntEnum):
    PENDING=0
    PICKED=1
    DELIVERED=2
    
@dataclass
class Task:

    task_id: int
    pick_cell: Coord
    drop_cell: Coord
    assigned_agent_id: int | None = None
    urgency: int | None = None
    deadline: int | None = None
    task_status: TaskStatus = TaskStatus.PENDING

class TaskGenerator:

    def __init__(self, grid: np.ndarray, start_indexes: np.ndarray, params: LayoutParams, placement_seed: int):

        self.grid = grid
        self.start_indexes = start_indexes
        self.placement_seed = placement_seed
        self.num_tasks = params.agent_count
        self.placement_ss = np.random.SeedSequence(spawn_key= (self.placement_seed, 0))
        self.rng = np.random.default_rng(self.placement_ss)
        
    def get_candidate_coordinates(self):

        """ function to select random coordinates for item cells and drop cells such that they are adjacent to a wall/shelf cell"""
        rmax, cmax = self.grid.shape
        # get all free cells in the grid (non wall/start end/holding)
        free_cells = np.argwhere(self.grid == 0)
        candidate_cells: Sequence[Coord] = []
       
        # filter from free cells where adjacent cells are not walls 
        for (r,c) in free_cells:
            for dr, dc  in CARDINAL_DELTAS:
                nr, nc = r + dr, c + dc
                if 0<=nr<rmax and 0<=nc<cmax and self.grid[nr, nc] == 1:
                   candidate_cells.append((r, c))
                   break

        if len(candidate_cells) == 0:
            return np.empty(shape = (0, 2), dtype = np.intp)
        
        return np.asarray(candidate_cells, dtype = np.intp)

    def select_random_cells(self):

        """function to select random coordinates from candidate cells to get pick and drop coordinates"""

        candidate_cells = self.get_candidate_coordinates()

        # check there are at least 2xtask cells to make unique pickup and drop locations
        assert len(candidate_cells) >= self.num_tasks*2

        chosen_indices = self.rng.choice(len(candidate_cells), size = self.num_tasks*2, replace = False)

        # slice out pick up and drop cells
        chosen_cells = candidate_cells[chosen_indices]
        pickup_cell_indices = chosen_cells[:self.num_tasks]
        drop_cell_indices =   chosen_cells[self.num_tasks:]

        # cast grid as those cells
        # self.grid[pickup_cell_indices[:, 0], pickup_cell_indices[:, 1]] = int(CellType.ITEM_CELL)
        # self.grid[drop_cell_indices[:, 0], drop_cell_indices[:, 1]] = int(CellType.DROP_SPOT)

        # return index arrays for convert to grid call
        return (pickup_cell_indices, drop_cell_indices)

    def generate_tasks_for_training(self):

        if self.num_tasks == 0: 
            return []

        pickup_indexes, drop_indexes = self.select_random_cells()

        # keep replace as true so that some tasks may have equal urgency / rank
        urgency_list = self.rng.choice(self.num_tasks, size = self.num_tasks)
        task_list = [Task(task_id = i,
                          pick_cell= (int(pickup_indexes[i][0]),int(pickup_indexes[i][1])), 
                          drop_cell= (int(drop_indexes[i][0]), int(drop_indexes[i][1])),
                          urgency= int(urgency_list[i])
                    ) for i in range(self.num_tasks)]
        
        assigned_list = assign_tasks_bipartite(self.grid, self.start_indexes, task_list)

        if all(x is None for x in assigned_list):
            raise ValueError("no assigned or reachable tasks found please retry")

        for agent_id, task_index in enumerate(assigned_list):

            if task_index is not None:
                task_list[task_index].assigned_agent_id = agent_id

        return task_list