import numpy
import env.layout_generator as lg
import torch, stable_baselines3, sb3_contrib
fact = torch.cuda.is_available()
print(fact)

arr = [0, 1, 1,0, 2]

from env.layout_generator import LayoutParams, Style

maze_params = LayoutParams(
    height=9,
width=9,
fov_size=3,
agent_count=3,
holding_cell_count=0,
style=Style(1),
max_retries=3,
obstacle_density=0.5,
max_fill=100,
wall_components=5,
go_straight=0.15
)
lg.generate_layout(maze_params, seed= 10)

warehouse_params = LayoutParams(
    height = 9,
 width = 9,
 fov_size = 3 ,
 agent_count = 3,
 holding_cell_count = 0, 
 style = Style(0),
 max_retries = 3,
 obstacle_density = 0.4, 
 max_fill = 100,

    # = 
 wall_width = 2,
 wall_height = 2,
 walls_in_row = 3,
 walls_rows = 3,
 bottom_gap = 1,
 horizontal_gap = 1, 
 vertical_gap = 1
)

random_params = LayoutParams(    height=9,
width=9,
fov_size=3,
agent_count=3,
holding_cell_count=0,
style=Style(1),
max_retries=3,
obstacle_density=0.5,
max_fill=100,
wall_components=5,
go_straight=0.15
)

lg.generate_layout(random_params, seed = 10)
lg.generate_layout(warehouse_params, seed = 10)
print(numpy.count_nonzero(arr))