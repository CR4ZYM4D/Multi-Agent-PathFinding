
import numpy as np
from env.grid import Grid
from collections.abc import Sequence

from env.pathfinding import bfs_distance_field, UNREACHABLE
from env.reachability import Coord

class GoalFieldCache:

    def __init__(self, grid: Grid, starts: Sequence[Coord], picks: Sequence[Coord], drops: Sequence[Coord]):

        self.grid = grid
        self.topo_id = grid.topo_id

        # convert the sequences to tuples
        self.start: tuple[Coord, ...] = tuple(starts)
        self.pick: tuple[Coord, ...] = tuple(picks)
        self.drop: tuple[Coord, ...] = tuple(drops)
       
        self.goal_fields: dict[tuple[str, Coord], np.ndarray] = {}
        # call field building function
        self.build_fields()
       
    def build_fields(self):
       
       for goal in (*self.start, *self.pick, *self.drop):
           self.get(goal)

    def get(self, goal: Coord):

        key = (self.topo_id, goal)
        value = self.goal_fields.get(key)
        if value is None:
            value = bfs_distance_field(self.grid, goal)
            self.goal_fields[key]= value

        return value

    def get_distance(self, pos: Coord, goal: Coord):

        r, c = pos
        return int (self.get(goal)[r, c]) 

    def pick_stack(self) -> np.ndarray:
            return self._stack(self.pick)
    
    def drop_stack(self) -> np.ndarray:
            return self._stack(self.drop)
    
    def start_stack(self) -> np.ndarray:
            return self._stack(self.start)
    
    def _stack(self, goals: Sequence[Coord]) -> np.ndarray:
        if not goals:
            return np.empty((0, self.grid.height, self.grid.width), dtype=np.int32)
        return np.stack([self.get(g) for g in goals], axis=0)
    
    def get_fov_slice(self, pos: Coord, goal: Coord, fill_value: int = UNREACHABLE) -> np.ndarray:
         field = self.get(goal)
         pad = self.grid.pad_width
         padded = np.pad(field, pad_width=pad, mode="constant", constant_values=fill_value)
         r, c = pos
         pr, pc = r + pad, c + pad
         return padded[pr - pad : pr + pad + 1, pc - pad : pc + pad + 1]
    
            