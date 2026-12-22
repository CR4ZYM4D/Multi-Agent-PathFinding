from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

from env.actions import Action
from env.reachability import Coord


class AgentState(IntEnum):
    # moving is active, 
    # stopped is when a higher priority agent or some condition makes it temporarily stop from moving but not free 
    # pick drop for the delay to simulate the agent picking or keeping target after reaching that cell
    # free stop for if agent has completed its tasks
    ACTIVE=0
    STOPPED=1
    PICK_DROP=2
    FREE=3

class ChainStage(IntEnum):
    TO_PICK=0
    TO_DROP=1
    TO_STOP=2
    STOP=3

class ControllerType(IntEnum):
    POLICY=0
    PHANTOM=1
    MODEL=2

@dataclass
class Agent:

    # agent details/metadata
    agent_id: int
    controller_type: ControllerType
    start_rest_spot: Coord
    current_position: Coord
    current_state: AgentState
    previous_position: Coord
    previous_action_proposed: Action
    previous_action_performed: Action
  
    # task sequence and item states 
    chain_stage: ChainStage
    assigned_tasks: Sequence[Coord]
    current_goal: Coord | None
    picked_item: bool

    # agent tick data
    start_tick: int
    #number of ticks for which agent can be stopped now 
    idle_ticks_remaining: int
    # number of ticks an agent has spent waiting to add to age 
    ticks_spent_waiting: int

    # agent priority value/rank 
    priority_value: int
    priority_rank: int

    