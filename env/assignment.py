import numpy as np

from env.tasks import Task


def assign_tasks_bipartite(raw_grid: np.ndarray,
                           start_indexes: np.ndarray,
                           tasks: list[Task])-> list[int| None] | np.ndarray:
            
    return []*len(start_indexes)
